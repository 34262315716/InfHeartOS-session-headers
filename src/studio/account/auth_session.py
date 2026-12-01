"""Account endpoints of the addon backend, all signed with the Tripo key.

They follow the backend convention that business failures are returned with
HTTP 200 and a non-zero outer ``code``; only ``code == -4`` is the
authentication family (-4000 no login headers or the adapter rejected the key /
account; -4001 and -4100 kept defensively), which means the key is confirmed
unusable and the session ends. ``-1/-1000`` (signature, clock or envelope
rejected) and ``-3/-6010`` (adapter unreachable) keep the session.

``/v1/auth/state``, ``/v1/auth/profile`` and ``/v1/auth/api-key/reset`` all
answer with the backend's ``LoginVo``: the profile (``id`` / ``nickname`` /
``avatar``), the ``apiKey`` the official LLM models take as ``Bearer`` and the
``genesisCp`` balance those models are settled in, and the VIP state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

from requests import Response

from .local_profile import prepare_avatar
from .error_report_data import redact_text
from .network import get_proxy_config, get_session, get_signed_session
from .vip import VipState
from ...logger import logger

if TYPE_CHECKING:
    from .credential import Credential

AUTH_ERROR_CODE = -4
ERR_TOKEN_EXPIRED = -4001
# ``LoginVo`` fields that are secrets or balances rather than profile data.
LLM_KEY_FIELDS: tuple[str, ...] = ("apiKey",)
GENESIS_CP_FIELDS: tuple[str, ...] = ("genesisCp",)

_REQUEST_TIMEOUT = 10
# Avatar pre-upload object keys: ``v3/{userId}/avatar/in/{setId}/0.{ext}`` now,
# ``v2/avatar/...`` from backends that predate the v3 layout; dev adds ``dev/``.
_AVATAR_OBJECT_KEY_PREFIX = re.compile(r"(?:dev/)?(?:v2/avatar/|v3/\d+/avatar/in/)")
_SIGNED_HEADER_NAMES = (
    "X-Dcc-App-Id", "X-Dcc-Timestamp", "X-Dcc-Nonce",
    "X-Dcc-Signature", "X-Dcc-Api-Key",
)


def _diagnostic_endpoint(url: str) -> str:
    """Omit URL credentials, query and fragment from authentication diagnostics."""
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme, parsed.netloc.rsplit("@", 1)[-1], parsed.path, "", ""))


def _log_state_response(response: Response, credential: Credential, body: dict) -> None:
    request = response.request
    headers = request.headers
    sensitive = (credential.token, headers.get("X-Dcc-Api-Key", ""),
                 headers.get("X-Dcc-Signature", ""))
    message = redact_text(str(body.get("errMsg") or ""), secrets=sensitive)
    response_id = redact_text(str(body.get("responseId") or ""), secrets=sensitive)
    missing = [name for name in _SIGNED_HEADER_NAMES if not headers.get(name)]
    log = logger.info if body.get("code") == 0 else logger.warning
    log(
        "[AccountAuth] state response endpoint=%s http=%s code=%s errCode=%s "
        "errMsg=%r response_id=%s request_id=%s key_fp=%s app_id=%s "
        "missing_headers=%s redirects=%s server_date=%s",
        _diagnostic_endpoint(str(request.url or "")), response.status_code,
        body.get("code"), body.get("errCode"), message[:240], response_id[:96],
        headers.get("X-Dcc-Request-Id", ""), credential.fingerprint,
        headers.get("X-Dcc-App-Id", ""), ",".join(missing) or "none",
        len(response.history), response.headers.get("Date", ""),
    )


@dataclass(frozen=True)
class LoginVo:
    """A ``LoginVo`` split into profile, LLM key, balance and membership state."""

    profile: dict[str, Any] = field(default_factory=dict)
    llm_key: str = field(default="", repr=False)  # kept in memory only, next to the profile
    genesis_cp: Decimal | None = None  # four-decimal balance; None when the backend sent none
    vip: VipState | None = None


@dataclass(frozen=True)
class LoginStateResult:
    ok: bool
    session_invalid: bool = False
    code: int | None = None
    err_code: int | None = None
    err_msg: str = ""
    profile: dict[str, Any] = field(default_factory=dict)
    llm_key: str = field(default="", repr=False)  # kept in memory only, next to the profile
    genesis_cp: Decimal | None = None
    vip: VipState | None = None

    @property
    def token_expired(self) -> bool:
        return self.session_invalid and self.err_code == ERR_TOKEN_EXPIRED


def decimal_or_none(value: object) -> Decimal | None:
    """Exact balance from a JSON number or numeric string; anything else is unknown."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        return None
    try:
        parsed = Decimal(str(value))
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def parse_login_vo(data: object) -> LoginVo:
    """Split a ``LoginVo`` payload into its account state and editable profile."""
    if not isinstance(data, dict):
        return LoginVo()
    profile = dict(data)
    llm_key = ""
    for name in LLM_KEY_FIELDS:
        value = profile.pop(name, None)
        if isinstance(value, str) and value.strip() and not llm_key:
            llm_key = value.strip()
    genesis_cp: Decimal | None = None
    for name in GENESIS_CP_FIELDS:
        value = profile.pop(name, None)
        if genesis_cp is None:
            genesis_cp = decimal_or_none(value)
    vip = VipState.from_payload(profile.pop("vip", None))
    return LoginVo(profile=profile, llm_key=llm_key, genesis_cp=genesis_cp, vip=vip)


def fetch_login_state(base_url: str, credential: Credential) -> LoginStateResult:
    """Signed GET /v1/auth/state: profile, LLM key, balance and membership."""
    endpoint = f"{base_url.rstrip('/')}/v1/auth/state"
    proxy_enabled, proxy_url = get_proxy_config()
    logger.info(
        "[AccountAuth] state request endpoint=%s key_fp=%s signed=%s proxy=%s",
        _diagnostic_endpoint(endpoint), credential.fingerprint, credential.auth is not None,
        _diagnostic_endpoint(proxy_url) if proxy_enabled and proxy_url else "direct",
    )
    resp = get_signed_session().get(
        endpoint,
        headers=credential.headers(),
        auth=credential.auth,
        timeout=_REQUEST_TIMEOUT,
    )
    if resp.status_code >= 400:
        logger.warning("[AccountAuth] state HTTP failure endpoint=%s http=%s key_fp=%s",
                       _diagnostic_endpoint(endpoint), resp.status_code, credential.fingerprint)
    resp.raise_for_status()
    body: dict = resp.json()
    if not isinstance(body, dict):
        raise ValueError("Login state response is not an object")
    _log_state_response(resp, credential, body)
    code = body.get("code")
    if code == 0:
        vo = parse_login_vo(body.get("data"))
        return LoginStateResult(ok=True, code=0, profile=vo.profile, llm_key=vo.llm_key,
                                genesis_cp=vo.genesis_cp, vip=vo.vip)
    return LoginStateResult(
        ok=False,
        session_invalid=code == AUTH_ERROR_CODE,
        code=code,
        err_code=body.get("errCode"),
        err_msg=body.get("errMsg", ""),
    )


def reset_llm_key(base_url: str, credential: Credential) -> LoginStateResult:
    """Signed POST /v1/auth/api-key/reset: rotate the official LLM key; the old key stops working at once.

    Sent without retries: a replayed rotation would invalidate the key the
    first reply handed out. Business rejections come back as a not-ok result
    like ``fetch_login_state`` (``session_invalid`` for the ``-4`` family);
    a success reply without a new key raises ``ValueError``.
    """
    if not credential:
        raise ValueError("Log in to reset the LLM key.")
    resp = get_signed_session().post(
        f"{base_url.rstrip('/')}/v1/auth/api-key/reset",
        headers=credential.headers(),
        auth=credential.auth,
        timeout=_REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    body = resp.json()
    if not isinstance(body, dict):
        raise ValueError("LLM key reset failed")
    code = body.get("code")
    if code != 0:
        logger.warning("LLM key reset rejected: code=%s errCode=%s", code, body.get("errCode"))
        return LoginStateResult(
            ok=False,
            session_invalid=code == AUTH_ERROR_CODE,
            code=code,
            err_code=body.get("errCode"),
            err_msg=body.get("errMsg", ""),
        )
    vo = parse_login_vo(body.get("data"))
    if not vo.llm_key:
        raise ValueError("LLM key reset failed")
    logger.info("LLM key reset succeeded")
    return LoginStateResult(ok=True, code=0, profile=vo.profile, llm_key=vo.llm_key,
                            genesis_cp=vo.genesis_cp, vip=vo.vip)


def update_profile(base_url: str, credential: Credential, *, nickname: str | None = None,
                   avatar: str | None = None) -> dict[str, Any]:
    """POST /v1/auth/profile and return the refreshed profile payload."""
    if not credential:
        raise ValueError("Sign in to edit your personal profile.")
    payload = {}
    if nickname is not None:
        if not isinstance(nickname, str) or not nickname.strip():
            raise ValueError("Nickname must be 2-16 characters.")
        nickname = nickname.strip()
        payload["nickname"] = nickname
    if avatar is not None:
        if not isinstance(avatar, str) or not avatar.strip():
            raise ValueError("Avatar must be an uploaded object key or URL.")
        avatar = avatar.strip()
        payload["avatar"] = avatar
    if not payload:
        raise ValueError("Provide a nickname or avatar to update.")
    logger.info("Updating remote profile: endpoint=%s/v1/auth/profile fields=%s",
                base_url.rstrip("/"), sorted(payload))
    resp = get_session().post(f"{base_url.rstrip('/')}/v1/auth/profile", headers=credential.headers(),
                              auth=credential.auth, json=payload, timeout=_REQUEST_TIMEOUT)
    resp.raise_for_status()
    body = resp.json()
    if not isinstance(body, dict):
        raise ValueError("Profile update failed")
    if body.get("code") != 0:
        logger.warning("Remote profile update rejected: code=%s errCode=%s",
                       body.get("code"), body.get("errCode"))
        raise RuntimeError(body.get("errMsg") or "Profile update failed")
    logger.info("Remote profile update succeeded: fields=%s", sorted(payload))
    if not isinstance(body.get("data"), dict):
        raise ValueError("Profile update failed")
    data = body["data"]
    if not isinstance(data.get("nickname"), str):
        raise ValueError("Profile update failed")
    return data


def is_avatar_object_key(key: str) -> bool:
    """Whether ``key`` is an object path the avatar pre-upload hands out."""
    return _AVATAR_OBJECT_KEY_PREFIX.match(key) is not None


def upload_avatar(base_url: str, credential: Credential, path: str) -> str:
    """Upload a prepared avatar using the dedicated authenticated ticket endpoint."""
    # providers.__init__ loads builders depending on Account during startup.
    from ..providers.oss_uploader import OssUploader

    if not credential:
        raise ValueError("Sign in to edit your personal profile.")
    png = prepare_avatar(path)
    logger.info("Avatar pre-upload started: fileType=png bytes=%s", len(png))
    response = get_session().post(
        f"{base_url.rstrip('/')}/v1/resource/avatar-upload-ticket",
        headers=credential.headers(), auth=credential.auth, json={"fileType": "png"}, timeout=_REQUEST_TIMEOUT)
    if response.status_code in (404, 501):
        raise ValueError("Avatar upload is not configured. Your avatar has not been changed.")
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict):
        raise ValueError("Profile update failed")
    if body.get("code") != 0:
        logger.warning("Avatar pre-upload rejected: code=%s errCode=%s",
                       body.get("code"), body.get("errCode"))
        raise RuntimeError(body.get("errMsg") or "Profile update failed")
    data = body.get("data")
    if not isinstance(data, dict):
        raise ValueError("Profile update failed")
    uploader = OssUploader(2, "Avatar")
    upload_map = data.get("uploadMap")
    if not isinstance(upload_map, dict):
        raise ValueError("Profile update failed")
    try:
        [(_, key)] = uploader.bind_upload_targets(upload_map, ["png"])
    except ValueError as error:
        raise ValueError("Profile update failed") from error
    if not is_avatar_object_key(key):
        raise ValueError("Profile update failed")
    with TemporaryDirectory(prefix="infheartos-avatar-upload-") as directory:
        prepared = Path(directory) / "avatar.png"
        prepared.write_bytes(png)
        uploader.upload_file(str(prepared), key, data)
    logger.info("Avatar upload succeeded")
    return key
