"""Automatic and manual region detection: two bounded probes, first valid wins.

Each probe is also timed: the account center shows how long each server took to
answer and recommends one. ``measure`` times both routes without choosing or
saving anything, so measuring again never switches the user's server.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import os
from pathlib import Path
from threading import Lock, Thread
import time

from .network import get_signed_session

from ..config.service_profiles import service_profile
from ...logger import logger


@dataclass(frozen=True)
class RegionSelection:
    region: str = "cn"
    source: str = "pending"


@dataclass(frozen=True)
class RouteTiming:
    """One probe of a server's route: how long it took (None when it failed) and the region it reported."""

    seconds: float | None
    answer: str | None = None


class RegionBootstrap:
    def __init__(self, path: Path, publish: Callable[[RegionSelection], None]) -> None:
        self.path = path
        self.publish = publish
        self.selection = RegionSelection()
        self.result: RegionSelection | None = None
        self._lock = Lock()
        self._remaining = 0
        self._generation = 0
        self._forced = False
        # Route timings by server ("cn", "ov"), and how many timing-only probes are still running.
        self.timings: dict[str, RouteTiming] = {}
        self._measuring = 0
        self._measure_generation = 0
        self.measured_at = 0.0

    @property
    def detecting(self) -> bool:
        return self._remaining > 0

    @property
    def measuring(self) -> bool:
        return self._measuring > 0 or self._remaining > 0

    @property
    def recommended(self) -> str | None:
        """The region the servers reported for this network, else the faster route; None before any timing."""
        with self._lock:
            timings = dict(self.timings)
        answers = [timing.answer for timing in timings.values() if timing.answer in ("cn", "ov")]
        if answers:
            return answers[0]
        reached = [(timing.seconds, key) for key, timing in timings.items() if timing.seconds is not None]
        return min(reached)[1] if reached else None

    def load(self) -> bool:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["region"] not in ("cn", "ov") or data["source"] not in ("manual", "auto", "legacy", "fallback"):
                return False
            self.selection = RegionSelection(data["region"], data["source"])
            return True
        except (OSError, ValueError, TypeError, KeyError):
            return False

    def choose(self, region: str, source: str = "manual") -> None:
        if region not in ("cn", "ov"):
            raise ValueError(f"Unknown region {region!r}")
        with self._lock:
            self._generation += 1
            self._remaining = 0
            self.result = None
            selection = RegionSelection(region, source)
            self._save(selection)
        self.publish(selection)

    def _save(self, selection: RegionSelection) -> None:
        self.selection = selection
        temporary = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps({"region": selection.region, "source": selection.source}), encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError as exc:
            logger.warning("[Account] region selection persistence failed (%s)", type(exc).__name__)

    def start(self, probe: Callable[[str], str | None] | None = None, *, force: bool = False,
              origins: tuple[str, str] | None = None) -> None:
        with self._lock:
            if self._remaining or (not force and self.selection.source not in ("pending", "fallback")):
                return
            self._generation += 1
            generation = self._generation
            self._remaining = 2
            self._forced = force
            self.result = None
            # A fresh snapshot invalidates queued publications from an earlier attempt.
            self.selection = RegionSelection(self.selection.region, self.selection.source)
        query = probe or probe_region
        # Never deduplicate equal URLs: each regional route is an independent attempt.
        routes = origins if origins is not None else (service_profile("cn").backend_origin, service_profile("ov").backend_origin)
        for route, origin in zip(("cn", "ov"), routes):
            Thread(target=self._run, args=(origin, generation, query, route), daemon=True).start()

    def measure(self, probe: Callable[[str], str | None] | None = None, *,
                origins: tuple[str, str] | None = None) -> bool:
        """Time both routes again without choosing or saving a region; returns whether probes started."""
        with self._lock:
            if self._measuring or self._remaining:
                return False
            self._measure_generation += 1
            generation = self._measure_generation
            self._measuring = 2
        query = probe or probe_region
        routes = origins if origins is not None else (service_profile("cn").backend_origin, service_profile("ov").backend_origin)
        for route, origin in zip(("cn", "ov"), routes):
            Thread(target=self._time, args=(origin, generation, query, route), daemon=True).start()
        return True

    def _timed(self, origin: str, probe: Callable[[str], str | None]) -> tuple[str | None, RouteTiming]:
        started = time.monotonic()
        try:
            region = probe(origin)
        except Exception as exc:
            logger.warning("[Account] region probe failed (%s)", type(exc).__name__)
            region = None
        answer = region if region in ("cn", "ov") else None
        return region, RouteTiming(time.monotonic() - started if answer is not None else None, answer)

    def _time(self, origin: str, generation: int, probe: Callable[[str], str | None], route: str) -> None:
        _region, timing = self._timed(origin, probe)
        with self._lock:
            if generation != self._measure_generation:
                return
            self.timings[route] = timing
            self._measuring = max(0, self._measuring - 1)
            if not self._measuring:
                self.measured_at = time.monotonic()

    def _run(self, origin: str, generation: int, probe: Callable[[str], str | None], route: str = "") -> None:
        region, timing = self._timed(origin, probe)
        publish = None
        with self._lock:
            if route:
                self.timings[route] = timing
                self.measured_at = time.monotonic()
            if generation != self._generation:
                return
            self._remaining -= 1
            if region in ("cn", "ov"):
                self._save(RegionSelection(region, "auto"))
                self.result = self.selection
                self._generation += 1
                self._remaining = 0
                publish = self.selection
            elif self._remaining == 0:
                if self._forced:
                    # An explicit retry must not discard the user's saved choice on failure.
                    self.result = RegionSelection(self.selection.region, "fallback")
                else:
                    self._save(RegionSelection("ov", "fallback"))
                    self.result = self.selection
                    publish = self.selection
        if publish is not None:
            self.publish(publish)


def probe_region(origin: str) -> str | None:
    # The no-retry session preserves the configured proxy and bounded attempts.
    with get_signed_session() as session:
        response = session.get(f"{origin.rstrip('/')}/v2/sys/region", timeout=(3, 5))
        response.raise_for_status()
        body = response.json()
    if not isinstance(body, dict) or body.get("code") != 0:
        logger.warning("[Account] region probe rejected: origin=%s code=%r errCode=%r", origin,
                       body.get("code") if isinstance(body, dict) else None,
                       body.get("errCode") if isinstance(body, dict) else None)
        return None
    data = body.get("data")
    value = data.get("region") if isinstance(data, dict) else data
    return {"CN": "cn", "OVERSEAS": "ov"}.get(value) if isinstance(value, str) else None
