"""Application-level credentials Tripo issues to this add-on, per region and environment.

One set per (region, env): the HMAC secret signs requests, the AES key seals
the user's API key, ``kid`` names the AES key so Tripo can rotate it (two ids
coexist during a rotation). They are handed over out of band and embedded in
the add-on; a missing entry means that region / environment cannot be used
yet and the Tripo login reports itself unavailable.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass

from ...config.service_profiles import service_profile
from .endpoints import ENV_PRODUCTION, ENV_STAGING, REGION_CN, REGION_OV


@dataclass(frozen=True)
class AppCredentials:
    app_id: str
    hmac_secret: str
    kid: str
    aes_key: bytes  # 32 bytes

    def __post_init__(self) -> None:
        if len(self.aes_key) != 32:
            raise ValueError("Tripo DCC aes_key must decode to 32 bytes")


def _from_base64(app_id: str, hmac_secret: str, kid: str, aes_key_b64: str) -> AppCredentials:
    return AppCredentials(app_id=app_id, hmac_secret=hmac_secret, kid=kid, aes_key=base64.b64decode(aes_key_b64))


# 由 Tripo 线下下发: CN staging (2026-09-22, 《DCC 接入国内测试密钥》), CN production
# (2026-09-23, 《DCC 接入凭据 (CN production)》); OV production
# (2026-10-29, 《Tripo DCC Partner API · 海外（OV）接入凭据》)。
_CREDENTIALS: dict[tuple[str, str], AppCredentials] = {
    (REGION_CN, ENV_STAGING): _from_base64(
        app_id="dcc",
        hmac_secret="7decf13179c9f39be06c979427d5366cc5ba4624fcda92b5f16eed08bfb63745",
        kid="v1",
        aes_key_b64="uYSOoBrxzxfaHyO5YyW/Th9Zx2w7ijl+hezZIpwt00I=",
    ),
    (REGION_CN, ENV_PRODUCTION): _from_base64(
        app_id="dcc",
        hmac_secret="838bb3db1d823adec04d147d93923ec828b80a9fd661e0a6f5809d3a622c66b2",
        kid="v1",
        aes_key_b64="4r2F1ornFQ3IyHbuebHie5ievaZAtnlAXrQPH1790XI=",
    ),
    (REGION_OV, ENV_STAGING): _from_base64(
        app_id="dcc",
        hmac_secret="565f7534824afba97cf23274e11c001736bbefb62e0d7f33bd2eaebbe8c9769a",
        kid="v1",
        aes_key_b64="c4lO1VomXFbcyHFO5MhtKCJnHRI6gIPbaCUB4thjmh4=",
    ),
    (REGION_OV, ENV_PRODUCTION): _from_base64(
        app_id="dcc",
        hmac_secret="c093c327464bf5ec3b263601d674b9a083af2cde309ffaec633854d07ee34843",
        kid="v1",
        aes_key_b64="hVYa9QJOFVFVom5dUmGigwaD5rZtydT/1uyt0jtd6W0=",
    ),
}


def app_credentials_for(region: str, env: str) -> AppCredentials | None:
    """Embedded credentials for ``(region, env)``; ``None`` when Tripo has not issued them."""
    try:
        profile = service_profile(region, env)
    except ValueError:
        return None
    return _CREDENTIALS.get((profile.credential_region, env))


__all__ = ["AppCredentials", "app_credentials_for"]
