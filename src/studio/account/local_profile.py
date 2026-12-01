"""Authenticated, local-only personal identity; resolving a profile performs no I/O.

Account login/startup warms the store. Avatar originals are converted to bounded,
content-addressed PNG files outside the add-on, so updates and moved source files
do not invalidate a saved profile. Neither credentials nor raw account IDs are
persisted here. This module has no UI, Blender or network dependency.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from threading import RLock
from typing import Protocol, runtime_checkable
from uuid import uuid4

from .session_scope import SessionScope
from ...logger import logger


DEFAULT_AVATAR = "user_status/avatar"
GUEST_AVATAR = "user_status/guest"
MAX_NICKNAME_LENGTH = 16
MIN_NICKNAME_LENGTH = 2
# The profile endpoint validates the nickname itself: 2-16 characters of
# Chinese, English, digits, hyphen and underscore, with fewer than 10 Chinese
# characters. Mirroring the rule client-side avoids a round trip that can only
# fail server-side.
MAX_NICKNAME_HANZI = 9
_NICKNAME_ALLOWED = re.compile(r"[0-9A-Za-z_\-\u4e00-\u9fff]+\Z")
MAX_TAG_LENGTH = 5
AVATAR_SIZE = 512
MAX_AVATAR_BYTES = 16 * 1024 * 1024
MAX_AVATAR_PIXELS = 32 * 1024 * 1024
_PROFILE_KEY = re.compile(r"[0-9a-f]{64}\Z")
_AVATAR_FILE = re.compile(r"[0-9a-f]{64}\.png\Z")
_AVATAR_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def default_avatar_source() -> str:
    """Absolute path of the bundled default portrait.

    The profile endpoint validates `avatar` as an OSS object path, so resetting
    to the default portrait means really uploading this file and pointing the
    account at the returned object key — neither the bundled asset key nor an
    empty string is an acceptable field value.
    """
    from ...utils.assets import STUDIO_ICONS_ROOT
    return str(STUDIO_ICONS_ROOT / "user_status" / "avatar.png")
_STORE: LocalProfileStore | None = None
_STORE_LOCK = RLock()


class LocalProfileError(ValueError):
    """A message ID translated by the caller, never by a worker thread."""

    def __init__(self, msgid: str):
        super().__init__(msgid)
        self.msgid = msgid


@dataclass(frozen=True)
class LocalProfile:
    profile_key: str = ""
    display_name: str = "Not Login"
    avatar_ref: str = GUEST_AVATAR
    revision: int = 0
    logged_in: bool = False
    editable: bool = False
    custom_nickname: str = ""
    custom_avatar: bool = False
    custom_tag: str = ""


class ProfileIdentity(Protocol):
    logged_in: bool
    account_id: str
    account_origin: str


@runtime_checkable
class RegionalProfileIdentity(Protocol):
    @property
    def service_scope(self) -> SessionScope: ...


def account_profile_key(account: ProfileIdentity | None) -> str:
    """Stable owner for profiles and inboxes, including logical regional isolation."""
    if account is None:
        return ""
    try:
        logged_in, account_id, account_origin = account.logged_in, account.account_id, account.account_origin
    except AttributeError:
        return ""  # Startup/partial owner snapshots have no trustworthy identity yet.
    if not logged_in:
        return ""
    if isinstance(account_id, bool) or not isinstance(account_id, (str, int)):
        return ""
    identity = str(account_id).strip()
    if not identity:
        return ""
    origin = str(account_origin or "").rstrip("/").lower()
    owner = origin + "\0" + identity
    if isinstance(account, RegionalProfileIdentity):
        scope = account.service_scope
        # Retain existing CN production profile/inbox keys. Other deployments
        # are namespaced even while their URL and account IDs use CN fixtures.
        if (scope.region, scope.deployment, scope.environment) != ("cn", "cn-v1", "production"):
            owner = scope.service_key + "\0" + owner
    return hashlib.sha256(owner.encode("utf-8")).hexdigest()


def _nickname(value: object) -> str:
    if not isinstance(value, str):
        raise LocalProfileError("Enter a valid nickname.")
    result = unicodedata.normalize("NFC", value).strip()
    if not result:
        return ""  # Blank restores the server-side nickname.
    if not MIN_NICKNAME_LENGTH <= len(result) <= MAX_NICKNAME_LENGTH:
        raise LocalProfileError("Nickname must be 2-16 characters.")
    if any(unicodedata.category(char).startswith("C") for char in result):
        raise LocalProfileError("Nickname cannot contain control characters.")
    if _NICKNAME_ALLOWED.fullmatch(result) is None:
        raise LocalProfileError("Nickname supports Chinese, English, digits, hyphen and underscore.")
    if sum(1 for char in result if "\u4e00" <= char <= "\u9fff") > MAX_NICKNAME_HANZI:
        raise LocalProfileError("Nickname allows at most 9 Chinese characters.")
    return result


def _tag(value: object, *, legacy: bool = False) -> str:
    if not isinstance(value, str):
        raise LocalProfileError("Enter a valid profile tag.")
    normalized = unicodedata.normalize("NFC", value)
    if any(unicodedata.category(char).startswith("C") for char in normalized):
        raise LocalProfileError("Profile tag cannot contain control characters.")
    result = normalized.strip()
    if len(result) > (8 if legacy else MAX_TAG_LENGTH):
        raise LocalProfileError("Profile tag must be 5 characters or fewer.")
    # Previous releases accepted eight characters. Keep their first five in
    # memory; loading never rewrites the user's saved profile.
    return result[:MAX_TAG_LENGTH]


def _fallback(account: object, key: str = "") -> LocalProfile:
    if account is None or not bool(getattr(account, "logged_in", False)):
        return LocalProfile()
    name = str(getattr(account, "nickname", "") or "").strip() or "You"
    avatar = str(getattr(account, "avatar", "") or getattr(account, "avatar_url", "") or "").strip()
    return LocalProfile(profile_key=key, display_name=name, avatar_ref=avatar or DEFAULT_AVATAR,
                        logged_in=True, editable=bool(key))


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + uuid4().hex + ".partial")
    try:
        with temporary.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _managed_avatar_valid(path: Path) -> bool:
    """Only lifecycle/edit paths use this bounded integrity check."""
    try:
        with path.open("rb") as handle:
            content = handle.read(MAX_AVATAR_BYTES + 1)
        return (bool(content) and len(content) <= MAX_AVATAR_BYTES
                and hashlib.sha256(content).hexdigest() == path.stem)
    except OSError:
        return False


def _avatar_png_oiio(path: Path) -> bytes:
    """Blender ships OIIO; this path does not require installing Pillow."""
    import numpy as np
    import OpenImageIO as oiio

    source = oiio.ImageBuf(str(path))
    spec = source.spec()
    if source.has_error or spec.width <= 0 or spec.height <= 0:
        raise LocalProfileError("The selected file is not a readable image.")
    if spec.width * spec.height > MAX_AVATAR_PIXELS:
        raise LocalProfileError("Avatar image dimensions are too large.")
    oriented = oiio.ImageBuf()
    if not oiio.ImageBufAlgo.reorient(oriented, source):
        raise LocalProfileError("The selected file is not a readable image.")
    pixels = oriented.get_pixels(oiio.UINT8)
    if pixels is None or pixels.ndim != 3 or pixels.shape[2] < 1:
        raise LocalProfileError("The selected file is not a readable image.")
    height, width, channels = pixels.shape
    size = min(width, height)
    pixels = pixels[(height - size) // 2:(height + size) // 2,
                    (width - size) // 2:(width + size) // 2]
    if channels in (1, 2):
        rgb = np.repeat(pixels[..., :1], 3, axis=2)
        alpha = pixels[..., 1:2] if channels == 2 else np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)
        pixels = np.concatenate((rgb, alpha), axis=2)
    elif channels == 3:
        pixels = np.concatenate((pixels, np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)), axis=2)
    else:
        pixels = pixels[..., :4]
    cropped = oiio.ImageBuf(np.ascontiguousarray(pixels))
    resized = oiio.ImageBuf(oiio.ImageSpec(AVATAR_SIZE, AVATAR_SIZE, 4, oiio.UINT8))
    if not oiio.ImageBufAlgo.resize(resized, cropped):
        raise LocalProfileError("The selected file is not a readable image.")
    with tempfile.TemporaryDirectory(prefix="infheartos-avatar-") as temporary:
        output = Path(temporary) / "avatar.png"
        if not resized.write(str(output)):
            raise LocalProfileError("The selected file is not a readable image.")
        return output.read_bytes()


def prepare_avatar(path: str | Path) -> bytes:
    """Validate a local image and flatten its first frame into a square PNG."""
    try:
        source = Path(path)
        if source.suffix.lower() not in _AVATAR_EXTENSIONS or not source.is_file():
            raise LocalProfileError("Choose a PNG, JPG, WebP, BMP or GIF image.")
        if source.stat().st_size > MAX_AVATAR_BYTES:
            raise LocalProfileError("Avatar image must be smaller than 16 MB.")
        try:
            from PIL import Image, ImageOps
        except ImportError:
            return _avatar_png_oiio(source)
        with Image.open(source) as image:
            if image.width * image.height > MAX_AVATAR_PIXELS:
                raise LocalProfileError("Avatar image dimensions are too large.")
            image.seek(0)
            square = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGBA"),
                                  (AVATAR_SIZE, AVATAR_SIZE), method=Image.Resampling.LANCZOS)
            output = io.BytesIO()
            square.save(output, format="PNG")
            return output.getvalue()
    except LocalProfileError:
        raise
    except Exception as exc:
        raise LocalProfileError("The selected file is not a readable image.") from exc


class LocalProfileStore:
    """Explicitly initialized store; ``resolve`` only reads its in-memory records."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self._records: dict[str, dict] = {}
        self._lock = RLock()
        self._load_error = False
        self._load()

    @property
    def path(self) -> Path:
        return self.directory / "profiles.json"

    def _load(self) -> None:
        try:
            if not self.path.exists():
                return
            if self.path.stat().st_size > 4 * 1024 * 1024:
                raise ValueError("Oversized profile store")
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema") != 1 or not isinstance(data.get("profiles"), dict):
                raise ValueError("Invalid profile store")
            checked_avatars = {}
            for key, raw in data["profiles"].items():
                if not isinstance(key, str) or not _PROFILE_KEY.fullmatch(key) or not isinstance(raw, dict):
                    continue
                try:
                    name = _nickname(raw.get("nickname", ""))
                    # Tags are additive schema-1 metadata. A malformed optional
                    # tag must not hide an otherwise usable nickname/avatar.
                    try:
                        tag = _tag(raw.get("tag", ""), legacy=True)
                    except LocalProfileError:
                        tag = ""
                    revision = raw.get("revision", 0)
                    if type(revision) is not int or revision < 0:
                        revision = 0
                    avatar = raw.get("avatar", "")
                    if not isinstance(avatar, str) or not _AVATAR_FILE.fullmatch(avatar):
                        avatar = ""
                    # Availability/integrity is checked once per file at load.
                    if avatar:
                        if avatar not in checked_avatars:
                            checked_avatars[avatar] = _managed_avatar_valid(self.directory / "avatars" / avatar)
                        if not checked_avatars[avatar]:
                            avatar = ""
                    self._records[key] = {"nickname": name, "avatar": avatar,
                                          "revision": revision, "tag": tag}
                except LocalProfileError:
                    continue
        except (OSError, ValueError, TypeError):
            self._load_error = True
            logger.warning("Local personal profile store could not be loaded", exc_info=True)

    def resolve(self, account: object) -> LocalProfile:
        key = account_profile_key(account)
        fallback = _fallback(account, key)
        if not key:
            return fallback
        with self._lock:
            record = self._records.get(key)
            if not record:
                return fallback
            server = getattr(account, "_auth_info", {})
            if isinstance(server, dict) and "nickname" in server:
                # Legacy local edits must never mask refreshed server identity.
                return replace(fallback, revision=record["revision"],
                               custom_tag=record.get("tag", ""))
            avatar = record.get("avatar", "")
            return LocalProfile(key, record["nickname"] or fallback.display_name,
                                str(self.directory / "avatars" / avatar) if avatar else fallback.avatar_ref,
                                record["revision"], True, True, record["nickname"],
                                bool(avatar), record.get("tag", ""))

    def _editable_key(self, account: object) -> str:
        if account is None or not bool(getattr(account, "logged_in", False)):
            raise LocalProfileError("Sign in to edit your personal profile.")
        key = account_profile_key(account)
        if not key:
            raise LocalProfileError("Account identity is not ready. Refresh your sign-in status and try again.")
        if self._load_error:
            raise LocalProfileError("Local profile data could not be loaded. Your saved data has been preserved.")
        return key

    def _commit(self, account: object, key: str, record: dict, avatar_png: bytes | None = None) -> LocalProfile:
        with self._lock:
            if self._editable_key(account) != key:
                raise LocalProfileError("The signed-in account changed. Please try again.")
            records = dict(self._records)
            record["revision"] = records.get(key, {}).get("revision", 0) + 1
            records[key] = record
            try:
                if avatar_png is not None:
                    avatar_path = self.directory / "avatars" / record["avatar"]
                    if not _managed_avatar_valid(avatar_path):
                        _write_atomic(avatar_path, avatar_png)
                content = json.dumps({"schema": 1, "profiles": records}, ensure_ascii=False, indent=2).encode("utf-8")
                _write_atomic(self.path, content)
            except OSError as exc:
                raise LocalProfileError("Could not save your personal profile.") from exc
            self._records = records
            return self.resolve(account)

    def save(self, account: object, nickname: str, avatar_path: str | Path | None = None,
             *, tag: str | None = None) -> LocalProfile:
        key = self._editable_key(account)
        name = _nickname(nickname)
        custom_tag = _tag(tag) if tag is not None else None
        prepared = prepare_avatar(avatar_path) if avatar_path is not None else None
        with self._lock:
            previous = self._records.get(key, {})
            avatar = previous.get("avatar", "")
            if custom_tag is None:
                custom_tag = previous.get("tag", "")
            if prepared is not None:
                avatar = hashlib.sha256(prepared).hexdigest() + ".png"
            return self._commit(account, key, {"nickname": name, "avatar": avatar,
                                              "tag": custom_tag}, prepared)

    def reset_avatar(self, account: object) -> LocalProfile:
        key = self._editable_key(account)
        with self._lock:
            previous = self._records.get(key, {})
            return self._commit(account, key, {"nickname": previous.get("nickname", ""),
                                              "avatar": "", "tag": previous.get("tag", "")})


def prepare_account(account: object | None = None) -> LocalProfileStore:
    """Called by lifecycle/login hooks or edit actions, never by draw resolution."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            from ..assets.paths import app_data_dir
            _STORE = LocalProfileStore(app_data_dir() / "profiles")
        return _STORE


def resolve_profile(account: object) -> LocalProfile:
    store = _STORE
    return store.resolve(account) if store is not None else _fallback(account, account_profile_key(account))


def save_profile(account: object, nickname: str, avatar_path: str | Path | None = None,
                 *, tag: str | None = None) -> LocalProfile:
    # Reject signed-out edit calls before even creating/loading a store.
    if account is None or not bool(getattr(account, "logged_in", False)):
        raise LocalProfileError("Sign in to edit your personal profile.")
    return prepare_account(account).save(account, nickname, avatar_path, tag=tag)


def reset_avatar(account: object) -> LocalProfile:
    if account is None or not bool(getattr(account, "logged_in", False)):
        raise LocalProfileError("Sign in to edit your personal profile.")
    return prepare_account(account).reset_avatar(account)


def capture_user_speaker(account: object | None = None) -> dict:
    """Freeze plain identity data at sending/queueing time; the session owns images."""
    if account is None:
        # Reading an existing account is safe from Agent workers; do not construct
        # the singleton there (initialization touches preference-backed services).
        from .core import Account
        account = Account._INSTANCE
    profile = resolve_profile(account)
    default_name = not profile.logged_in or (not profile.custom_nickname and profile.display_name == "You")
    return {
        "kind": "user",
        "name": "You" if not profile.logged_in else profile.display_name,
        "name_translations": {"zh_HANS": "你", "en_US": "You"} if default_name else {},
        "avatar": profile.avatar_ref,
        "avatar_fallback": DEFAULT_AVATAR if profile.logged_in else GUEST_AVATAR,
        "profile_key": profile.profile_key,
        "revision": profile.revision,
    }
