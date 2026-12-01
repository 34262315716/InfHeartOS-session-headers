"""Origin-owned announcement cache with background reads and main-thread publication."""
from __future__ import annotations

from collections.abc import Callable, Iterable
import json
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import Protocol

import requests

from ..account.announcements import Announcement, fetch_announcements
from ...logger import logger
from ...timer import Timer

CACHE_SECONDS = 300.0
SEEN_LIMIT = 200


class AnnouncementHost(Protocol):
    @property
    def base_url(self) -> str: ...


class Announcements:
    def __init__(self, host: AnnouncementHost, *, clock: Callable[[], float] = monotonic) -> None:
        self.host = host
        self._clock = clock
        self._origin = host.base_url
        self._serial = 0
        self._active = True
        self._fetched_at = 0.0
        self.rows: tuple[Announcement, ...] | None = None
        self.loading = False
        self.error = ""
        self.thread: Thread | None = None

    def sync_origin(self) -> bool:
        origin = self.host.base_url
        if origin == self._origin:
            return False
        self._origin = origin
        self._serial += 1
        self.rows = None
        self.loading = False
        self.error = ""
        self._fetched_at = 0.0
        return True

    @property
    def origin(self) -> str:
        return self._origin

    def refresh(self, *, force: bool = False) -> bool:
        self.sync_origin()
        if not self._active or self.loading:
            return False
        if not force and (self.error or (self.rows is not None and self._clock() - self._fetched_at < CACHE_SECONDS)):
            return False
        self._serial += 1
        self.loading = True
        self.error = ""
        self.thread = Thread(target=self._send, args=(self._origin, self._serial),
                             name="InfHeartOS-announcements", daemon=True)
        self.thread.start()
        return True

    def _send(self, origin: str, serial: int) -> None:
        rows: tuple[Announcement, ...] | None = None
        error: Exception | None = None
        try:
            rows = fetch_announcements(origin)
        except Exception as exc:
            error = exc
        Timer.put(lambda: self._finish(origin, serial, rows, error))

    def _finish(self, origin: str, serial: int, rows: tuple[Announcement, ...] | None,
                error: Exception | None) -> None:
        if not self._active:
            return
        self.sync_origin()
        if origin != self._origin or serial != self._serial:
            return
        self.loading = False
        if error is not None:
            logger.warning("Announcement fetch failed (%s): %s", type(error).__name__, error)
            self.error = ("Announcement request timed out" if isinstance(error, requests.Timeout) else
                          "Network connection failed" if isinstance(error, requests.RequestException) else
                          "Could not load announcements")
        elif rows is not None:
            self.rows = rows
            self._fetched_at = self._clock()

    def shutdown(self) -> None:
        self._active = False
        self._serial += 1
        self.loading = False


class SeenAnnouncements:
    """Announcement ids the user has already been shown, kept per backend origin."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._origins: dict[str, list[int]] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            logger.warning("Seen announcements could not be read: %s", exc)
            return
        origins = data.get("origins") if isinstance(data, dict) else None
        if isinstance(origins, dict):
            for origin, ids in origins.items():
                if isinstance(origin, str) and isinstance(ids, list):
                    self._origins[origin] = [value for value in ids
                                             if isinstance(value, int) and not isinstance(value, bool)]

    def ids(self, origin: str) -> frozenset[int]:
        self._load()
        return frozenset(self._origins.get(origin, ()))

    def unseen(self, origin: str, rows: Iterable[Announcement]) -> tuple[Announcement, ...]:
        seen = self.ids(origin)
        return tuple(row for row in rows if row.id not in seen)

    def mark(self, origin: str, rows: Iterable[Announcement]) -> bool:
        """Record ``rows`` as shown; returns whether anything new was saved."""
        self._load()
        known = self._origins.setdefault(origin, [])
        added = [row.id for row in rows if row.id not in known]
        if not added:
            return False
        known.extend(added)
        del known[:-SEEN_LIMIT]
        self._save()
        return True

    def _save(self) -> None:
        text = json.dumps({"origins": self._origins}, ensure_ascii=False, indent=1)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".tmp")
            partial.write_bytes(text.encode("utf-8"))
            partial.replace(self.path)
        except OSError as exc:
            logger.warning("Seen announcements could not be saved: %s", exc)
