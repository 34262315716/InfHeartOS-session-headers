"""Background download and installation of local image AI components.

One worker thread fetches the missing artifacts in order. The UI polls an
immutable ``DownloadSnapshot`` each frame; nothing in here touches Blender.

Each artifact lists one or more mirrors. Before the first file from a host is
fetched, every host is probed in parallel and the fastest goes first. A source
that errors, stops sending or crawls below ``SourcePolicy.min_speed`` is
dropped for the next one, which resumes the partial file with a range request.
A final lenient pass retries the sources fastest first and accepts a slow one
rather than failing.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from requests.adapters import HTTPAdapter

from ....logger import logger
from ....network import get_session
from .catalog import Artifact, ModelSpec, RuntimeSpec
from .store import COMPLETE_SENTINEL, LocalAIStore

DownloadPhase = Literal["idle", "downloading", "installing", "ready", "failed", "cancelled"]
# Yields the body of ``url`` from byte ``offset`` in chunks; closing the iterator releases the connection.
Transport = Callable[[str, int], Iterator[bytes]]
Clock = Callable[[], float]
# Bytes per second ``url`` sustains over a short sample; 0 when it cannot be reached.
Probe = Callable[[str], float]

# Small chunks keep the bar moving on slow links and let a crawling source show up quickly.
_CHUNK = 64 << 10
_SPEED_WINDOW = 1.5
# Connect quickly, and drop a source that sends nothing for the read timeout.
_TIMEOUT = (10.0, 20.0)
_CONNECT_RETRIES = 1
# A probe stops after this much data or time; every host is probed at once.
_PROBE_BYTES = 256 << 10
_PROBE_SECONDS = 4.0
_PROBE_GRACE = 2.0


class DownloadCancelled(Exception):
    pass


class CorruptDownload(Exception):
    """The received bytes are wrong, so resuming them from another mirror cannot help."""


class SourceTooSlow(Exception):
    pass


@dataclass(frozen=True)
class SourcePolicy:
    """When a source that still sends, but crawls, is abandoned for the next mirror."""

    min_speed: float = 96 * 1024
    window: float = 20.0


@dataclass(frozen=True)
class DownloadSnapshot:
    phase: DownloadPhase = "idle"
    item: str = ""
    item_index: int = 0
    item_count: int = 0
    done: int = 0
    total: int = 0
    speed: float = 0.0
    error: str = ""
    # Host serving ``item`` right now; changes when the download switches mirrors.
    source: str = ""
    # The mirrors are being timed before the download starts.
    probing: bool = False

    @property
    def fraction(self) -> float | None:
        return min(1.0, self.done / self.total) if self.total > 0 else None

    @property
    def active(self) -> bool:
        return self.phase in ("downloading", "installing")


def requests_transport(url: str, offset: int) -> Iterator[bytes]:
    session = get_session()
    # Fail over to the next mirror instead of letting urllib3 back off on a dead one.
    session.mount("https://", HTTPAdapter(max_retries=_CONNECT_RETRIES))
    session.mount("http://", HTTPAdapter(max_retries=_CONNECT_RETRIES))
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with closing(session), session.get(url, stream=True, headers=headers, timeout=_TIMEOUT) as response:
        response.raise_for_status()
        # A server that ignores the range resends the whole body.
        skip = offset if response.status_code != 206 else 0
        for chunk in response.iter_content(_CHUNK):
            if skip:
                if len(chunk) <= skip:
                    skip -= len(chunk)
                    continue
                chunk, skip = chunk[skip:], 0
            yield chunk


def source_host(url: str) -> str:
    return urlsplit(url).netloc


class LocalAIDownloads:
    """Owns at most one download worker; ``close`` cancels and joins it."""

    def __init__(self, store: LocalAIStore, transport: Transport = requests_transport,
                 policy: SourcePolicy = SourcePolicy(), clock: Clock = time.monotonic,
                 probe: Probe | None = None) -> None:
        self.store = store
        self._transport = transport
        self._probe = probe or self._probe_with_transport
        self._policy = policy
        self._clock = clock
        self._lock = threading.Lock()
        self._snapshot = DownloadSnapshot()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        # Only the worker touches these: the host that last finished a file goes
        # first next time, hosts dropped this session go last.
        self._preferred_host = ""
        self._demoted_hosts: set[str] = set()
        # Probed throughput per host, measured once per run.
        self._host_speed: dict[str, float] = {}

    def snapshot(self) -> DownloadSnapshot:
        with self._lock:
            return self._snapshot

    def start(self, runtime: RuntimeSpec, models: tuple[ModelSpec, ...]) -> bool:
        """Fetch whatever is missing; False if a download is already running."""
        if self._thread is not None and self._thread.is_alive():
            return False
        pending = self.store.missing(runtime, models)
        self._cancel = threading.Event()
        total = sum(item.size for item in pending)
        self._publish(DownloadSnapshot("downloading" if pending else "ready", item_count=len(pending), total=total))
        if not pending:
            return True
        self._thread = threading.Thread(target=self._run, args=(runtime, models, pending, self._cancel),
                                        name="local-ai-download", daemon=True)
        self._thread.start()
        return True

    def cancel(self) -> None:
        self._cancel.set()

    def reset(self) -> None:
        """Forget a finished, failed or cancelled run's snapshot."""
        if not self.snapshot().active:
            self._publish(DownloadSnapshot())

    def close(self, timeout: float = 5.0) -> None:
        self._cancel.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)

    # --- worker ---------------------------------------------------------------------

    def _publish(self, snapshot: DownloadSnapshot) -> None:
        with self._lock:
            self._snapshot = snapshot

    def _update(self, **changes: str | int | float) -> None:
        with self._lock:
            self._snapshot = replace(self._snapshot, **changes)

    def _run(self, runtime: RuntimeSpec, models: tuple[ModelSpec, ...], pending: tuple[Artifact, ...],
             cancel: threading.Event) -> None:
        base = 0
        self._host_speed.clear()
        try:
            for index, artifact in enumerate(pending):
                self._update(phase="downloading", item=artifact.filename, item_index=index, done=base, speed=0.0)
                part = self._download(artifact, base, cancel)
                try:
                    if artifact == runtime.artifact:
                        self._update(phase="installing")
                        self._install_runtime(part, runtime)
                    else:
                        spec = next(spec for spec in models if spec.artifact == artifact)
                        target = self.store.model_path(spec)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(part, target)
                finally:
                    part.unlink(missing_ok=True)
                base += artifact.size
            self._update(phase="ready", done=base, speed=0.0, source="")
        except DownloadCancelled:
            self._update(phase="cancelled", speed=0.0, source="", probing=False)
        except Exception as error:  # noqa: BLE001 - surfaced to the user
            logger.warning("Local AI download failed: %s", error)
            self._update(phase="failed", speed=0.0, source="", probing=False,
                         error=str(error) or type(error).__name__)

    def _download(self, artifact: Artifact, base: int, cancel: threading.Event) -> Path:
        self.store.downloads_dir.mkdir(parents=True, exist_ok=True)
        part = self.store.downloads_dir / f".{artifact.sha256[:16]}.{os.getpid()}.part"
        part.unlink(missing_ok=True)
        # Best throughput each source sustained, to order the lenient pass.
        observed: dict[str, float] = {}
        last_error: Exception | None = None
        try:
            self._measure(artifact.urls, cancel)
            for lenient in (False, True):
                switch_when_slow = not lenient and len(artifact.urls) > 1
                for url in self._source_order(artifact.urls, observed, lenient):
                    host = source_host(url)
                    try:
                        self._fetch(url, part, artifact, base, cancel, switch_when_slow, observed)
                    except DownloadCancelled:
                        raise
                    except CorruptDownload as error:
                        part.unlink(missing_ok=True)
                        last_error = error
                    except Exception as error:  # noqa: BLE001 - the next source resumes the partial file
                        last_error = error
                    else:
                        self._preferred_host = host
                        self._demoted_hosts.discard(host)
                        return part
                    self._demoted_hosts.add(host)
                    logger.info("Local AI source %s dropped for %s: %s", host, artifact.filename,
                                str(last_error) or type(last_error).__name__)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Download failed for {artifact.filename}: {last_error}")

    def _measure(self, urls: tuple[str, ...], cancel: threading.Event) -> None:
        """Probe every host not yet timed this run, in parallel; a host that does not answer scores 0."""
        pending = {source_host(url): url for url in urls if source_host(url) not in self._host_speed}
        if len(urls) < 2 or not pending:
            return
        self._update(probing=True, source="", speed=0.0)
        results: dict[str, float] = {}
        lock = threading.Lock()

        def run(host: str, url: str) -> None:
            speed = self._probe(url)
            with lock:
                results[host] = speed

        threads = [threading.Thread(target=run, args=item, name="local-ai-probe", daemon=True)
                   for item in pending.items()]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + _PROBE_SECONDS + _PROBE_GRACE
        while (alive := [thread for thread in threads if thread.is_alive()]) and time.monotonic() < deadline:
            if cancel.is_set():
                raise DownloadCancelled()
            alive[0].join(0.05)
        if cancel.is_set():
            raise DownloadCancelled()
        with lock:
            for host in pending:
                self._host_speed[host] = results.get(host, 0.0)
        self._update(probing=False)
        logger.info("Local AI source speeds: %s", ", ".join(
            f"{host} {self._host_speed[host] / 1024:.0f} KB/s" for host in pending))

    def _probe_with_transport(self, url: str) -> float:
        start = time.monotonic()
        received = 0
        try:
            with closing(self._transport(url, 0)) as chunks:
                for chunk in chunks:
                    received += len(chunk)
                    if received >= _PROBE_BYTES or time.monotonic() - start >= _PROBE_SECONDS:
                        break
        except Exception:  # noqa: BLE001 - an unreachable source just ranks last
            return 0.0
        return received / max(time.monotonic() - start, 1e-3)

    def _source_order(self, urls: tuple[str, ...], observed: dict[str, float], lenient: bool) -> list[str]:
        """Fastest probed host first, hosts dropped this run last; the lenient pass trusts observed speed."""
        if lenient:
            return sorted(urls, key=lambda url: -max(observed.get(url, 0.0),
                                                       self._host_speed.get(source_host(url), 0.0)))

        def rank(url: str) -> tuple[bool, float, bool]:
            host = source_host(url)
            return host in self._demoted_hosts, -self._host_speed.get(host, 0.0), host != self._preferred_host

        return sorted(urls, key=rank)

    def _fetch(self, url: str, part: Path, artifact: Artifact, base: int, cancel: threading.Event,
               switch_when_slow: bool, observed: dict[str, float]) -> None:
        received = part.stat().st_size if part.exists() else 0
        digest = hashlib.sha256()
        if received:
            with part.open("rb") as existing:
                while block := existing.read(_CHUNK * 16):
                    digest.update(block)
        host = source_host(url)
        self._update(source=host, done=base + received, speed=0.0)
        now = self._clock()
        window_start, window_bytes, speed = now, 0, 0.0
        slow_start, slow_bytes = now, 0
        with closing(self._transport(url, received)) as chunks, part.open("ab") as handle:
            for chunk in chunks:
                if cancel.is_set():
                    raise DownloadCancelled()
                received += len(chunk)
                if received > artifact.size:
                    raise CorruptDownload(f"{artifact.filename} is larger than expected")
                digest.update(chunk)
                handle.write(chunk)
                now = self._clock()
                window_bytes += len(chunk)
                elapsed = now - window_start
                if elapsed >= _SPEED_WINDOW:
                    speed = window_bytes / elapsed
                    window_start, window_bytes = now, 0
                slow_bytes += len(chunk)
                slow_elapsed = now - slow_start
                if slow_elapsed >= self._policy.window:
                    rate = slow_bytes / slow_elapsed
                    observed[url] = max(observed.get(url, 0.0), rate)
                    if switch_when_slow and rate < self._policy.min_speed and received < artifact.size:
                        raise SourceTooSlow(f"{host} is sending {rate / 1024:.0f} KB/s")
                    slow_start, slow_bytes = now, 0
                self._update(done=base + received, speed=speed)
        if cancel.is_set():
            raise DownloadCancelled()
        if received != artifact.size:
            raise ConnectionError(f"{artifact.filename} is incomplete ({received} of {artifact.size} bytes)")
        if digest.hexdigest() != artifact.sha256:
            raise CorruptDownload(f"{artifact.filename} failed its integrity check")

    def _install_runtime(self, wheel: Path, runtime: RuntimeSpec) -> None:
        target = self.store.runtime_dir(runtime)
        if self.store.runtime_ready(runtime):
            return
        tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(tmp)
            if not (tmp / "onnxruntime" / "__init__.py").is_file():
                raise RuntimeError(f"{runtime.artifact.filename} does not contain onnxruntime")
            (tmp / COMPLETE_SENTINEL).write_text(json.dumps(
                {"wheel": runtime.artifact.filename, "sha256": runtime.artifact.sha256,
                 "installed_at": time.time()}, sort_keys=True), encoding="utf-8")
            shutil.rmtree(target, ignore_errors=True)
            os.replace(tmp, target)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
