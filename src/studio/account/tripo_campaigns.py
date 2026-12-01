"""Read and cache regional campaign snapshots directly from Tripo."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import re
from threading import Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING

import requests

from .tripo_dcc import TripoDccClient, adapter_base_url, app_credentials_for
from ..config.tripo_endpoints import relay_api_base_url
from ..core.exception import StudioException, TripoUnavailableException
from ...logger import logger

if TYPE_CHECKING:
    from .session_scope import SessionScope
    from ..core.pricing import PriceAmount


_REFRESH_SECONDS = 120
_MAX_AGE_SECONDS = 300
_CAMPAIGN_TIMEOUT = (8.0, 8.0)
_P_MODEL = re.compile(r"P[0-9]")
_FACTOR = re.compile(r"0\.[0-9]{2}")
_DAILY_TIME = re.compile(r"[0-9]{2}:[0-9]{2}")
_ZONES = {"UTC": timezone.utc, "Asia/Shanghai": timezone(timedelta(hours=8))}
_MODEL_ROUTES = frozenset({"generation/image-to-model", "generation/multiview-to-model", "generation/text-to-model"})
_CENT = Decimal("0.01")

JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True)
class TripoCampaign:
    categories: frozenset[str]
    factor: Decimal
    starts_at: datetime
    ends_at: datetime
    zone: timezone
    daily_start: time | None = None
    daily_end: time | None = None

    def active_at(self, now: datetime) -> bool:
        if not self.starts_at <= now < self.ends_at:
            return False
        if self.daily_start is None or self.daily_end is None:
            return True
        local = now.astimezone(self.zone).time()
        if self.daily_start > self.daily_end:
            return local >= self.daily_start or local < self.daily_end
        return self.daily_start <= local < self.daily_end


@dataclass(frozen=True)
class CampaignSnapshot:
    campaigns: tuple[TripoCampaign, ...]
    valid_until: datetime

    def factor_at(self, category: str, now: datetime) -> Decimal | None:
        if now >= self.valid_until:
            return None
        return min((row.factor for row in self.campaigns if category in row.categories and row.active_at(now)),
                   default=None)


def _timestamp(value: JsonValue) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Missing campaign timestamp")
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("Campaign timestamps must be in UTC")
    return stamp


def _daily_time(value: JsonValue) -> time:
    if not isinstance(value, str) or not _DAILY_TIME.fullmatch(value):
        raise ValueError("Invalid campaign time of day")
    return time.fromisoformat(value)


def _parse_campaign(row: JsonValue) -> TripoCampaign:
    if not isinstance(row, dict):
        raise ValueError("Invalid campaign entry")
    categories = row.get("categories")
    if not isinstance(categories, list) or not categories or not all(isinstance(key, str) and key for key in categories):
        raise ValueError("Invalid campaign categories")
    factor = row.get("discount_factor")
    if not isinstance(factor, str) or not _FACTOR.fullmatch(factor) or Decimal(factor) < Decimal("0.30"):
        raise ValueError("Invalid campaign discount factor")
    zone = row.get("timezone")
    if not isinstance(zone, str) or zone not in _ZONES:
        raise ValueError("Unknown campaign timezone")
    start, end = _timestamp(row.get("start_at")), _timestamp(row.get("end_at"))
    if start >= end:
        raise ValueError("Invalid campaign time range")
    daily_start, daily_end = row.get("daily_start"), row.get("daily_end")
    if daily_start is None and daily_end is None:
        return TripoCampaign(frozenset(categories), Decimal(factor), start, end, _ZONES[zone])
    return TripoCampaign(frozenset(categories), Decimal(factor), start, end, _ZONES[zone],
                         _daily_time(daily_start), _daily_time(daily_end))


def parse_campaign_snapshot(rows: list[dict], *, fetched_at: datetime) -> CampaignSnapshot:
    return CampaignSnapshot(tuple(_parse_campaign(row) for row in rows),
                            fetched_at + timedelta(seconds=_MAX_AGE_SECONDS))


def fetch_campaign_snapshot(region: str, environment: str) -> CampaignSnapshot:
    app = app_credentials_for(region, environment)
    if app is None:
        raise TripoUnavailableException()
    client = TripoDccClient(adapter_base_url(region, environment), app, timeout=_CAMPAIGN_TIMEOUT)
    return parse_campaign_snapshot(client.campaigns(), fetched_at=datetime.now(timezone.utc))


def _category(scope: SessionScope, endpoint_url: str, model: str) -> str:
    prefix = relay_api_base_url(scope.region, scope.environment) + "/"
    if not endpoint_url.startswith(prefix):
        return ""
    route = endpoint_url[len(prefix):]
    if route == "generation/image-to-splat":
        return "model_3d_standard"
    if route in _MODEL_ROUTES and model:
        return "model_3d_p" if _P_MODEL.match(model) else "model_3d_standard"
    if route == "models/texture":
        return "model_process"
    return ""


@dataclass
class _FeedEntry:
    snapshot: CampaignSnapshot | None = None
    refresh_after: float = 0.0
    expires_at: float = 0.0
    loading: bool = False


class TripoCampaignFeed:
    """One asynchronous cache per Tripo region and environment."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._entries: dict[tuple[str, str], _FeedEntry] = {}

    def estimate(self, scope: SessionScope, endpoint_url: str, model: str, list_price: PriceAmount | None,
                 *, batch_count: int = 1) -> PriceAmount | None:
        if list_price is None or list_price <= 0 or batch_count < 1:
            return None
        category = _category(scope, endpoint_url, model)
        if not category:
            return None
        snapshot = self._snapshot(scope)
        if snapshot is None:
            return None
        factor = snapshot.factor_at(category, datetime.now(timezone.utc))
        if factor is None:
            return None
        original = Decimal(str(list_price))
        per_task = (original * factor / batch_count).quantize(_CENT, rounding=ROUND_HALF_UP)
        discounted = per_task * batch_count
        return float(discounted) if discounted < original else None

    def _snapshot(self, scope: SessionScope) -> CampaignSnapshot | None:
        now = monotonic()
        deployment = (scope.region, scope.environment)
        with self._lock:
            entry = self._entries.setdefault(deployment, _FeedEntry())
            snapshot = entry.snapshot if now < entry.expires_at else None
            if entry.loading or now < entry.refresh_after:
                return snapshot
            entry.loading = True
        try:
            Thread(target=self._refresh, args=(*deployment, entry), daemon=True,
                   name="InfHeartOS-tripo-campaigns").start()
        except RuntimeError:
            with self._lock:
                entry.loading = False
                entry.refresh_after = now + _REFRESH_SECONDS
        return snapshot

    def _refresh(self, region: str, environment: str, entry: _FeedEntry) -> None:
        snapshot = None
        try:
            snapshot = fetch_campaign_snapshot(region, environment)
            if snapshot.valid_until <= datetime.now(timezone.utc):
                snapshot = None
        except (requests.RequestException, StudioException, ValueError):
            logger.debug("Tripo campaign feed unavailable")
        finally:
            with self._lock:
                now = monotonic()
                if snapshot is not None:
                    entry.snapshot = snapshot
                    entry.expires_at = now + _MAX_AGE_SECONDS
                entry.refresh_after = now + _REFRESH_SECONDS
                entry.loading = False
