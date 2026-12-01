"""Background preparation of model previews: a native scene, texture tiers and covers.

One low-priority Blender process (``preview_prep_worker``) imports each model
once, outside the user's session. Opening a prepared model appends its native
scene instead of running the importer and loads tier files instead of
decoding textures. Jobs run one at a time, most urgent first: an open
preview, then covers and models on screen, then the import backlog. Results
reach the main thread through ``Timer``; nothing here touches Blender data
off the main thread.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
import enum
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time

import bpy

from .import_service import model_dependencies
from .preview_proxy import file_stamp
from ...logger import logger
from ...timer import Timer

PREP_VERSION = 1
PROTOCOL = "IHO-PREP "
CACHE_BYTES = 2 * 1024 ** 3
# Models at or below either bound import within about 0.25 s in the session, sooner
# than a preparation that may queue behind another model.
SYNC_TRIANGLES = 400_000
SYNC_BYTES = 16 * 1024 * 1024
VISIBLE_LIMIT = 12
IDLE_SECONDS = 30.0
JOB_SECONDS = 180.0
START_SECONDS = 60.0


class Priority(enum.IntEnum):
    OPEN = 0
    VISIBLE = 1
    BACKGROUND = 2


@dataclass(frozen=True)
class CoverRequest:
    """The in-session cover's camera and color settings, captured on the main thread."""
    rotation: tuple[float, float, float, float]
    orthographic: bool
    lens: float
    sensor_width: float
    view: dict[str, str | float]
    frame: int
    resolution: int
    output: str


@dataclass(frozen=True)
class PreparedPreview:
    directory: Path
    scene: Path
    triangles: int
    vertices: int
    missing_textures: tuple[str, ...]
    # Image identity (the image's ``iho_preview_image`` property) to tier files by long edge.
    tiers: dict[str, dict[int, Path]]
    # The importer's raw bounding-box size; empty for previews prepared before it was recorded.
    dimensions: tuple[float, ...] = ()


def _merge_cover(job: "_Job", cover: CoverRequest | None) -> None:
    """Fold a cover request into a job; a second output gets a copy of the rendered one."""
    if cover is None:
        return
    if job.cover is None:
        job.cover = cover
    elif cover.output != job.cover.output and cover.output not in job.cover_copies:
        job.cover_copies.append(cover.output)


@dataclass
class _Job:
    key: str
    source: str
    priority: Priority
    order: int
    prepare: bool
    cover: CoverRequest | None = None
    callbacks: list[Callable[[bool, str], None]] = field(default_factory=list)
    # Outputs of cover requests merged into this job; each receives a copy of ``cover.output``.
    cover_copies: list[str] = field(default_factory=list)


def estimate_triangles(path: Path) -> int | None:
    """Triangles a glTF declares in its JSON; None for other formats or unreadable files."""
    try:
        if path.suffix.lower() == ".glb":
            with path.open("rb") as handle:
                header = handle.read(20)
                if len(header) < 20 or header[:4] != b"glTF":
                    return None
                length, kind = struct.unpack_from("<II", header, 12)
                if kind != 0x4E4F534A:
                    return None
                document = json.loads(handle.read(length))
        elif path.suffix.lower() == ".gltf":
            document = json.loads(path.read_text(encoding="utf-8"))
        else:
            return None
        accessors = document.get("accessors", [])
        total = 0
        for mesh in document.get("meshes", []):
            for primitive in mesh.get("primitives", []):
                if primitive.get("mode", 4) != 4:
                    continue
                index = primitive.get("indices", primitive.get("attributes", {}).get("POSITION"))
                if isinstance(index, int) and 0 <= index < len(accessors):
                    total += int(accessors[index].get("count", 0)) // 3
        return total
    except (OSError, ValueError, struct.error, AttributeError, TypeError):
        return None


def imports_quickly(path: Path) -> bool:
    """Small models import in the session without a noticeable stall."""
    triangles = estimate_triangles(path)
    if triangles is not None:
        return triangles <= SYNC_TRIANGLES
    try:
        return path.stat().st_size <= SYNC_BYTES
    except OSError:
        return True


class PreviewPrepService:
    def __init__(self, root: Path, blender: str = "") -> None:
        self.directory = root / "cache" / "preview_scenes" / f"v{PREP_VERSION}"
        self._blender = blender or bpy.app.binary_path
        self._version = list(bpy.app.version[:2])
        self._worker = Path(__file__).with_name("preview_prep_worker.py")
        self._lock = threading.Condition()
        self._jobs: dict[str, _Job] = {}
        self._running: _Job | None = None
        self._order = 0
        self._stopping = False
        self._paused = False
        self._disabled = ""
        self._thread: threading.Thread | None = None
        # Owned by the supervisor thread; shared only so shutdown can stop it.
        self._process: subprocess.Popen | None = None
        # Main-thread memo, per session.
        self._keys: dict[str, tuple[tuple[int, int], str]] = {}
        self._prepared: set[str] = set()
        self._checked: set[str] = set()
        self._failed: dict[str, str] = {}

    @property
    def available(self) -> bool:
        return not self._disabled and not self._stopping

    def key(self, source: str) -> str | None:
        """Cache key of a model file's current state; None when it cannot be read."""
        path = Path(source)
        try:
            stat = path.stat()
        except OSError:
            return None
        state = (stat.st_size, stat.st_mtime_ns)
        known = self._keys.get(source)
        if known is not None and known[0] == state:
            return known[1]
        payload = [PREP_VERSION, self._version, str(path.resolve()), *state]
        key = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        self._keys[source] = (state, key)
        return key

    def lookup(self, source: str) -> PreparedPreview | None:
        """A valid prepared preview of ``source``, reading only its manifest and file stamps."""
        key = self.key(source)
        if key is None or self._busy(key):
            return None
        prepared = self._read(key)
        self._checked.add(key)
        if prepared is not None:
            self._prepared.add(key)
        else:
            self._prepared.discard(key)
        return prepared

    def state(self, source: str) -> str:
        """``queued``/``running`` while a preparation is pending, ``failed`` after one failed."""
        known = self._keys.get(source)
        if known is None:
            return ""
        key = known[1]
        with self._lock:
            if self._running is not None and self._running.key == key and self._running.prepare:
                return "running"
            if key in self._jobs and self._jobs[key].prepare:
                return "queued"
        return "failed" if key in self._failed else ""

    def request(self, source: str, priority: Priority, *, prepare: bool = True, cover: CoverRequest | None = None,
                done: Callable[[bool, str], None] | None = None) -> bool:
        """Queue work for a model. False when nothing can run: callers keep their in-session path."""
        if not self.available:
            return False
        key = self.key(source)
        if key is None:
            return False
        if prepare and key not in self._checked:
            self.lookup(source)
        prepare = prepare and key not in self._prepared and key not in self._failed
        if not prepare and cover is None:
            return key in self._prepared
        self._paused = bpy.app.is_job_running("RENDER")
        with self._lock:
            running = self._running
            if running is not None and running.key == key:
                if (running.prepare or not prepare) and (running.cover is not None or cover is None):
                    _merge_cover(running, cover)
                    if done is not None:
                        running.callbacks.append(done)
                    return True
                # The running job prepares this model already; a queued one only adds the cover.
                prepare = prepare and not running.prepare
            job = self._jobs.get(key)
            if job is None:
                self._order += 1
                job = self._jobs[key] = _Job(key, source, priority, self._order, prepare, cover)
            else:
                job.prepare = job.prepare or prepare
                _merge_cover(job, cover)
                if priority < job.priority:
                    self._order += 1
                    job.priority, job.order = priority, self._order
            if done is not None:
                job.callbacks.append(done)
            if priority == Priority.VISIBLE:
                visible = sorted((item for item in self._jobs.values()
                                  if item.priority == Priority.VISIBLE and not item.callbacks and item.cover is None),
                                 key=lambda item: item.order)
                for stale in visible[:-VISIBLE_LIMIT]:
                    # Rows scrolled away long ago no longer need a head start.
                    del self._jobs[stale.key]
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._supervise, name="iho-preview-prep", daemon=True)
                self._thread.start()
            self._lock.notify_all()
        return True

    def forget(self) -> None:
        """Drop the session's memo of prepared previews; call before deleting the directory."""
        self._prepared.clear()
        self._checked.clear()
        self._failed.clear()

    def delete_directory(self) -> None:
        """Delete every prepared preview. Worker threads may call this."""
        shutil.rmtree(self.directory, ignore_errors=True)

    def shutdown(self) -> None:
        with self._lock:
            self._stopping = True
            jobs = list(self._jobs.values())
            self._jobs.clear()
            self._lock.notify_all()
        process = self._process
        if process is not None:
            self._stop(process)
        for job in jobs:
            for callback in job.callbacks:
                callback(False, "Preview preparation stopped")

    def _busy(self, key: str) -> bool:
        with self._lock:
            return key in self._jobs and self._jobs[key].prepare or (
                self._running is not None and self._running.key == key and self._running.prepare)

    def _read(self, key: str) -> PreparedPreview | None:
        directory = self.directory / key
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("version") != PREP_VERSION or manifest.get("blender") != self._version:
                return None
            for item in manifest["sources"]:
                if file_stamp(Path(item[0])) != item:
                    return None
            scene = directory / "scene.blend"
            tiers = {ident: {int(edge): directory / "tiers" / name for edge, name in files.items()}
                     for ident, files in manifest["tiers"].items()}
            if not scene.is_file() or not all(path.is_file() for files in tiers.values() for path in files.values()):
                return None
            # Recently used previews survive the cache budget longest.
            os.utime(directory)
            dimensions = manifest.get("dimensions", [])
            if not (isinstance(dimensions, list) and len(dimensions) == 3
                    and all(isinstance(value, (int, float)) for value in dimensions)):
                dimensions = []
            return PreparedPreview(directory, scene, int(manifest["triangles"]), int(manifest["vertices"]),
                                   tuple(manifest.get("missing_textures", ())), tiers,
                                   tuple(float(value) for value in dimensions))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _finish(self, job: _Job, ok: bool, error: str) -> None:
        """Main thread, through Timer."""
        if ok and job.cover is not None:
            # Before any callback: a callback may delete the output it owns.
            for output in job.cover_copies:
                try:
                    shutil.copyfile(job.cover.output, output)
                except OSError:
                    logger.warning("Could not copy a model cover to %s", output)
        if ok and job.prepare:
            self._prepared.add(job.key)
            self._checked.add(job.key)
            with self._lock:
                queued = self._jobs.get(job.key)
                if queued is not None:
                    queued.prepare = False
        elif not ok:
            self._failed[job.key] = error
            logger.warning("Preview preparation failed: %s", error)
        for callback in job.callbacks:
            try:
                callback(ok, error)
            except Exception:
                logger.exception("Preview preparation callback failed")
        self._paused = bpy.app.is_job_running("RENDER")
        with self._lock:
            self._lock.notify_all()

    def _supervise(self) -> None:
        idle_since = time.monotonic()
        worker: tuple[subprocess.Popen, queue.SimpleQueue] | None = None
        while True:
            with self._lock:
                while not self._stopping and (not self._jobs or self._paused):
                    if time.monotonic() - idle_since > IDLE_SECONDS:
                        break
                    self._lock.wait(timeout=1.0)
                if self._stopping or not self._jobs:
                    # Idle: the worker process ends; a later request starts a new thread.
                    self._thread = None
                    break
                job = min(self._jobs.values(), key=lambda item: (item.priority, item.order))
                del self._jobs[job.key]
                self._running = job
            if worker is None or worker[0].poll() is not None:
                worker = self._spawn()
            ok, error = self._run(job, worker) if worker is not None else (False, self._disabled)
            if not ok and worker is not None and worker[0].poll() is None and error.endswith("timed out"):
                self._stop(worker[0])
            with self._lock:
                self._running = None
            Timer.put((self._finish, job, ok, error))
            idle_since = time.monotonic()
            if ok and job.prepare:
                self._trim()
        if worker is not None:
            self._stop(worker[0])

    def _run(self, job: _Job, worker: tuple[subprocess.Popen, queue.SimpleQueue]) -> tuple[bool, str]:
        process, lines = worker
        try:
            source = Path(job.source)
            sources = [file_stamp(source), *(file_stamp(path) for path in model_dependencies(source))]
            self.directory.mkdir(parents=True, exist_ok=True)
            message = {"id": job.key, "source": job.source, "sources": sources,
                       "prepare": {"output": str(self.directory / job.key)} if job.prepare else None,
                       "cover": asdict(job.cover) if job.cover is not None else None}
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
        except Exception as error:
            return False, f"{type(error).__name__}: {error}"
        deadline = time.monotonic() + JOB_SECONDS
        while True:
            try:
                line = lines.get(timeout=max(.1, deadline - time.monotonic()))
            except queue.Empty:
                return False, "Preview preparation timed out"
            if line is None:
                return False, "Preview preparation stopped"
            try:
                reply = json.loads(line)
            except ValueError:
                continue
            if reply.get("id") == job.key:
                return bool(reply.get("ok")), str(reply.get("error", ""))

    def _command(self) -> list[str]:
        return [self._blender, "--background", "--factory-startup", "--disable-autoexec", "--threads", "2",
                "--python-exit-code", "1", "--python", str(self._worker)]

    def _spawn(self) -> tuple[subprocess.Popen, queue.SimpleQueue] | None:
        """Start the worker process; None (and the service disabled) when it cannot start."""
        command = self._command()
        options = {}
        if sys.platform == "win32":
            options["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                       bufsize=1, **options)
        except OSError as error:
            self._disabled = str(error)
            return None
        if sys.platform != "win32":
            try:
                os.setpriority(os.PRIO_PROCESS, process.pid, 10)
            except OSError:
                pass
        lines: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        threading.Thread(target=self._read_lines, args=(process, lines), name="iho-preview-prep-output",
                         daemon=True).start()
        try:
            ready = lines.get(timeout=START_SECONDS)
        except queue.Empty:
            ready = None
        if ready is None or not json.loads(ready).get("ready"):
            self._stop(process)
            self._disabled = "The preview worker did not start"
            return None
        self._process = process
        return process, lines

    @staticmethod
    def _read_lines(process: subprocess.Popen, lines: queue.SimpleQueue) -> None:
        for line in process.stdout:
            if line.startswith(PROTOCOL):
                lines.put(line[len(PROTOCOL):])
        lines.put(None)

    @staticmethod
    def _stop(process: subprocess.Popen) -> None:
        try:
            process.stdin.close()
            process.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            process.kill()

    def _trim(self) -> None:
        """Keep the cache within its budget, oldest use first. Supervisor thread."""
        try:
            entries = []
            for path in self.directory.iterdir():
                if path.name.startswith("."):
                    # A worker that crashed mid-job leaves its work directory behind.
                    if time.time() - path.stat().st_mtime > 3600:
                        shutil.rmtree(path, ignore_errors=True)
                    continue
                if path.is_dir():
                    size = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
                    entries.append((path.stat().st_mtime, size, path))
            total = sum(size for _time, size, _path in entries)
            for _time, size, path in sorted(entries):
                if total <= CACHE_BYTES:
                    break
                shutil.rmtree(path, ignore_errors=True)
                total -= size
        except OSError:
            pass
