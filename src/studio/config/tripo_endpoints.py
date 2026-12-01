"""Tripo hosts by region and environment (adapter doc §1, §4.0, §6.1).

Two regions (CN / overseas) each run a staging and a production deployment of
the DCC adapter. The adapter relays ``/provider/dcc/v1/api/<path>`` to
apiv3 ``/v3/<path>``; as a DCC partner every apiv3 call goes through it (Tripo
reserves direct apiv3 access for standalone API developers). The developers
site is where users register, top up and manage keys.

Lives in ``config`` so :class:`~.url_config.URLConfigManager` can compose the
Tripo base URL without depending on the ``account`` package; ``account.tripo_dcc``
re-exports these names.
"""

from __future__ import annotations

from .service_profiles import service_profile

REGION_CN = "cn"
REGION_OV = "ov"
REGIONS = (REGION_CN, REGION_OV)

ENV_STAGING = "staging"
ENV_PRODUCTION = "production"
ENVS = (ENV_STAGING, ENV_PRODUCTION)

DCC_PREFIX = "/provider/dcc/v1"
RELAY_SEGMENT = "/api"

# ``(identifier, label, description)`` for the preference enum and the Studio
# settings dropdown, so both surfaces offer the same choices and wording.
TRIPO_REGION_ITEMS: tuple[tuple[str, str, str], ...] = (
    (REGION_CN, "China (tripo3d.com)", "Accounts registered on developers.tripo3d.com"),
    (REGION_OV, "Global (tripo3d.ai)", "Accounts registered on developers.tripo3d.ai"),
)

# Both production regions are available through the centralized service profiles.
TRIPO_REGION_SELECTABLE = True


def adapter_base_url(region: str, env: str) -> str:
    return service_profile(region, env).adapter_origin


def dcc_path(entry: str) -> str:
    """``/provider/dcc/v1/<entry>``: the path that is signed and requested."""
    return f"{DCC_PREFIX}/{entry.lstrip('/')}"


def relay_api_base_url(region: str, env: str) -> str:
    """Base for apiv3 paths through the relay; append the apiv3 path without ``/v3``."""
    return f"{adapter_base_url(region, env)}{DCC_PREFIX}{RELAY_SEGMENT}"


def developers_url(region: str, env: str) -> str:
    return service_profile(region, env).developers_origin


__all__ = [
    "DCC_PREFIX",
    "ENVS",
    "ENV_PRODUCTION",
    "ENV_STAGING",
    "REGIONS",
    "REGION_CN",
    "REGION_OV",
    "RELAY_SEGMENT",
    "TRIPO_REGION_ITEMS",
    "TRIPO_REGION_SELECTABLE",
    "adapter_base_url",
    "dcc_path",
    "developers_url",
    "relay_api_base_url",
]
