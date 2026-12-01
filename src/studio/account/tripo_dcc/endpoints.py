"""Tripo hosts by region and environment; the tables live in ``config.tripo_endpoints``.

``URLConfigManager`` composes the Tripo base URL from the same tables, so they
sit in ``config`` (which ``account`` already depends on) and are re-exported
here for the adapter client and the login flow.
"""

from __future__ import annotations

from ...config.tripo_endpoints import (
    DCC_PREFIX,
    ENVS,
    ENV_PRODUCTION,
    ENV_STAGING,
    REGIONS,
    REGION_CN,
    REGION_OV,
    RELAY_SEGMENT,
    adapter_base_url,
    dcc_path,
    developers_url,
    relay_api_base_url,
)

__all__ = [
    "DCC_PREFIX",
    "ENVS",
    "ENV_PRODUCTION",
    "ENV_STAGING",
    "REGIONS",
    "REGION_CN",
    "REGION_OV",
    "RELAY_SEGMENT",
    "adapter_base_url",
    "dcc_path",
    "developers_url",
    "relay_api_base_url",
]
