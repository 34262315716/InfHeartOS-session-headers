"""Explicit, cancellable model proxies. Workers never touch the open document."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from .import_service import model_dependencies


def file_stamp(path: Path) -> list:
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def proxy_key(source: Path) -> str:
    stamps = [file_stamp(p) for p in (source, *model_dependencies(source))]
    return hashlib.sha256(json.dumps([1, stamps]).encode()).hexdigest()


def valid_proxy(directory: Path) -> str:
    try:
        info = json.loads((directory / "manifest.json").read_text())
        if all(file_stamp(Path(stamp[0])) == stamp for stamp in info["sources"]):
            target = directory / "preview.blend"
            if target.is_file() and target.stat().st_size:
                return str(target)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return ""


@dataclass(frozen=True)
class ProxyProgress:
    state: str = "idle"
    phase: str = ""
    path: str = ""
    error: str = ""


class PreviewProxy:
    def __init__(self) -> None:
        self._progress = ProxyProgress()
        self._cancel = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def progress(self) -> ProxyProgress:
        with self._lock:
            return self._progress

    def _set(self, state: str, phase: str = "", path: str = "", error: str = "") -> None:
        with self._lock:
            self._progress = ProxyProgress(state, phase, path, error)

    def start(self, source: str, cache: Path, blender: str) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._cancel = threading.Event()
        self._set("running", "Preparing preview proxy")
        self._thread = threading.Thread(target=self._run, args=(Path(source), cache, blender), daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def _run(self, source: Path, cache: Path, blender: str) -> None:
        process: subprocess.Popen | None = None
        try:
            key = proxy_key(source)
            cache.mkdir(parents=True, exist_ok=True)
            destination = cache / key
            existing = valid_proxy(destination)
            if existing:
                self._set("ready", path=existing)
                return
            with tempfile.TemporaryDirectory(prefix=".proxy-", dir=cache) as temporary:
                work = Path(temporary)
                initial = [file_stamp(p) for p in (source, *model_dependencies(source))]
                (work / "input.json").write_text(json.dumps({"source": str(source), "sources": initial}))
                worker = Path(__file__).with_name("preview_proxy_worker.py")
                with (work / "worker.log").open("w") as output:
                    process = subprocess.Popen([blender, "--background", "--factory-startup", "--disable-autoexec",
                        "--threads", "2", "--python-exit-code", "1", "--python", str(worker), "--", str(work)],
                        stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        if self._cancel.wait(.15):
                            process.terminate()
                            try:
                                process.wait(timeout=3)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                            self._set("cancelled")
                            return
                        try:
                            phase = (work / "phase.txt").read_text()
                        except OSError:
                            continue
                        self._set("running", phase)
                if self._cancel.is_set():
                    self._set("cancelled")
                    return
                if process.returncode or not valid_proxy(work):
                    raise RuntimeError("Preview proxy could not be generated")
                if destination.exists():
                    shutil.rmtree(destination)
                os.replace(work, destination)
                self._trim(cache, destination)
                self._set("ready", path=str(destination / "preview.blend"))
        except (OSError, ValueError, RuntimeError) as error:
            self._set("failed", error=str(error))
        finally:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()

    @staticmethod
    def _trim(cache: Path, keep: Path) -> None:
        directories = sorted((p for p in cache.iterdir() if p.is_dir() and not p.name.startswith('.')),
                             key=lambda p: p.stat().st_mtime_ns, reverse=True)
        total, count = 0, 0
        for path in [keep, *(p for p in directories if p != keep)]:
            size = sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
            total, count = total + size, count + 1
            if path != keep and (count > 4 or total > 512 * 1024 * 1024):
                shutil.rmtree(path)
