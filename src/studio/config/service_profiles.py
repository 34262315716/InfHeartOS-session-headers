"""One deployment table for regional backend, adapter, website and signing identity."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServiceProfile:
    region: str
    deployment: str
    environment: str
    backend_origin: str
    adapter_origin: str
    developers_origin: str
    credential_region: str


# Keep the production deployment IDs and the existing CN staging identity.
_PROFILES: dict[tuple[str, str], ServiceProfile] = {
    ("cn", "production"): ServiceProfile(
        "cn", "cn-v1", "production", "https://api-addon.acggit.com",
        "https://openapi-partner.tripo3d.com", "https://developers.tripo3d.com", "cn",
    ),
    ("cn", "staging"): ServiceProfile(
        "cn", "cn-v1", "staging", "https://api-addon.acggit.com",
        "https://openapi-partner-staging.tripo3d.com", "https://developers-staging.tripo3d.com", "cn",
    ),
    ("ov", "production"): ServiceProfile(
        "ov", "ov-v1", "production", "https://api-addon-ovs.acggit.com",
        "https://openapi-partner.tripo3d.ai", "https://developers.tripo3d.ai", "ov",
    ),
    ("ov", "staging"): ServiceProfile(
        "ov", "ov-v1", "staging", "https://api-addon-ovs.acggit.com",
        "https://connect-staging.tripo3d.ai", "https://developers-staging.tripo3d.ai", "ov",
    ),
}


def service_profile(region: str, environment: str = "production") -> ServiceProfile:
    try:
        return _PROFILES[(region, environment)]
    except KeyError:
        raise ValueError(f"Unknown service region/environment {region!r}/{environment!r}") from None
