"""Prepare exact video stills off-thread; Blender only adopts completed PNGs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
import struct
import tempfile
import time
from threading import Event, Lock
import zlib


_EXECUTOR = None
_JOBS = {}
_LOCK = Lock()
# Main-thread-owned deliveries. Retain cancellation even after a poll has
# queued its action, so file loads cannot apply an old drop to a new scene.
_PENDING_TRANSFERS = {}


def cancel_video_previews(app=None):
    """Cancel one composer's deliveries, or all preview owners on unload/load."""
    global _EXECUTOR
    for owner, finish in tuple(_PENDING_TRANSFERS.values()):
        if app is None or owner is app:
            finish()
    if app is not None:
        return
    with _LOCK:
        jobs = tuple(_JOBS.values())
        executor, _EXECUTOR = _EXECUTOR, None
        for job in jobs:
            job.owners = 0
            job.cancelled.set()
    for job in jobs:
        if job.future is not None:
            job.future.cancel()
        _cleanup_job(job)
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)


def _cancel_before_load(*_args):
    from ..studio.panels.app import AIStudio

    try:
        for app in AIStudio.list_apps():
            app.cancel_pending_asset_transfers()
    finally:
        cancel_video_previews()


def register_video_preview_lifecycle():
    import bpy

    if _cancel_before_load not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(bpy.app.handlers.persistent(_cancel_before_load))


def unregister_video_preview_lifecycle():
    import bpy

    while _cancel_before_load in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_cancel_before_load)
    cancel_video_previews()


@dataclass
class _PreviewJob:
    path: str
    cancelled: Event
    future: object = None
    owners: int = 1
    timestamp: float = -1.0


def _png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)


def _write_rgba_png(path, data, cancelled):
    """The decoder already supplies sRGB uint8 RGBA in PNG scanline order."""
    height, width, channels = data.shape
    if channels != 4 or str(data.dtype) != "uint8" or not width or not height:
        raise ValueError("Video frame has no readable RGBA pixels")
    compressor = zlib.compressobj(level=3)
    compressed = []
    for row in data:
        if cancelled.is_set():
            return
        compressed.append(compressor.compress(b"\0" + row.tobytes()))
    compressed.append(compressor.flush())
    content = (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
               + _png_chunk(b"sRGB", b"\0") + _png_chunk(b"IDAT", b"".join(compressed)) + _png_chunk(b"IEND", b""))
    if cancelled.is_set():
        return
    # Only the main thread creates this directory; workers never recreate it after cancellation.
    temporary = Path(path).with_suffix(".part")
    temporary.write_bytes(content)
    if not cancelled.is_set():
        temporary.replace(path)


def _decode_frame(path, timestamp, frame_index, cancelled):
    from ..studio.video_decoder import FFmpegDecoder

    decoder = FFmpegDecoder(queue_size=3, compute_float=False)
    try:
        info = decoder.open(path, max_dimension=1920)
        target = timestamp
        if target < 0 and frame_index > 0:
            target = frame_index / max(info.fps, 1.0)
        if target > 0:
            decoder.seek(target)
        deadline = time.monotonic() + 5.0
        previous = None
        while not cancelled.is_set() and time.monotonic() < deadline:
            frame = decoder.decode_next_frame()
            if frame is not None:
                if target < 0 or abs(frame.pts - target) <= 1e-7:
                    return frame
                if frame.pts > target:
                    return previous if previous is not None else frame
                previous = frame
            elif decoder.eof:
                break
            else:
                cancelled.wait(0.01)
        if not cancelled.is_set() and previous is not None:
            return previous
        if not cancelled.is_set():
            raise RuntimeError("Video preview is unavailable")
        return None
    finally:
        decoder.close()


def write_first_video_frame_png(source: str, target: Path) -> bool:
    """Write a still using Blender's bundled decoder and publish it atomically."""
    cancelled = Event()
    frame = _decode_frame(source, -1.0, 0, cancelled)
    if frame is None:
        return False
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / target.name
        _write_rgba_png(staged, frame.data, cancelled)
        staged.replace(target)
    return True


def request_video_preview(path, *, timestamp=-1.0, frame_index=-1, frame=None):
    """Return an owned future PNG path immediately, retaining actual frame pixels."""
    global _EXECUTOR
    directory = Path(tempfile.mkdtemp(prefix="bas_video_still_"))
    output = str(directory / "frame.png")
    job = _PreviewJob(output, Event(), timestamp=float(frame.pts) if frame is not None else timestamp)

    def prepare():
        if job.cancelled.is_set():
            return output
        selected = frame if frame is not None else _decode_frame(path, timestamp, frame_index, job.cancelled)
        if selected is not None and not job.cancelled.is_set():
            job.timestamp = float(selected.pts)
            _write_rgba_png(output, selected.data, job.cancelled)
        return output

    with _LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="BASVideoStill")
        _JOBS[output] = job
        job.future = _EXECUTOR.submit(prepare)
    job.future.add_done_callback(lambda _future: _cleanup_job(job))
    return output


def _cleanup_job(job):
    global _EXECUTOR
    with _LOCK:
        if job.owners or job.future is None or not job.future.done():
            return
        _JOBS.pop(job.path, None)
        executor = _EXECUTOR if not _JOBS else None
        if executor is not None:
            _EXECUTOR = None
    shutil.rmtree(Path(job.path).parent, ignore_errors=True)
    if executor is not None:
        executor.shutdown(wait=False)


def retain_video_preview(path):
    with _LOCK:
        job = _JOBS.get(path)
        if job is None or job.cancelled.is_set():
            return None
        job.owners += 1
        return job


def release_video_preview(path):
    with _LOCK:
        job = _JOBS.get(path)
        if job is None:
            return
        job.owners = max(0, job.owners - 1)
        if not job.owners:
            job.cancelled.set()
    if job.cancelled.is_set() and job.future is not None:
        job.future.cancel()
    _cleanup_job(job)


def video_preview_ready(path):
    with _LOCK:
        job = _JOBS.get(path)
    return (job is None or (job.future is not None and job.future.done()
                           and not job.cancelled.is_set() and job.future.exception() is None)) and Path(path).is_file()


def prepare_video_payloads_async(app, payload, callback, *, valid=None, on_error=None, on_cancel=None):
    """Keep the captured drop target alive until its stills are ready; never wait in UI."""
    import bpy
    from ..studio.gui.asset_drag_payload import bundle_asset_payloads, iter_asset_payloads

    owned = []

    def capture(item):
        if item.items:
            return bundle_asset_payloads(capture(child) for child in item.items)
        if getattr(item, "group_items", ()):
            return replace(item, group_items=tuple(capture(child) for child in item.group_items))
        if item.media_kind != "video":
            return item
        path = bpy.path.abspath(item.preview_path) if item.preview_path else ""
        job = retain_video_preview(path) if path else None
        if job is None and not (path and Path(path).is_file()):
            path = request_video_preview(bpy.path.abspath(item.path), timestamp=item.video_time, frame_index=item.video_frame)
            job = _JOBS[path]
        if job is not None:
            owned.append(job)
        return replace(item, preview_path=path)

    def resolved(item):
        if item.items:
            return bundle_asset_payloads(resolved(child) for child in item.items)
        if getattr(item, "group_items", ()):
            return replace(item, group_items=tuple(resolved(child) for child in item.group_items))
        return (replace(item, video_time=_JOBS[item.preview_path].timestamp)
                if item.media_kind == "video" and item.preview_path in _JOBS else item)

    try:
        captured = capture(payload)
    except Exception:
        for job in owned:
            release_video_preview(job.path)
        raise
    state = {"scheduled": False, "finished": False, "timer": None}

    def alive():
        try:
            return not app.is_closed() and not app.should_exit() and (valid is None or valid())
        except (ReferenceError, RuntimeError):
            return False

    def finish(*, from_timer=False):
        if not state["finished"]:
            state["finished"] = True
            _PENDING_TRANSFERS.pop(id(state), None)
            timer, state["timer"] = state["timer"], None
            if timer is not None and not from_timer and bpy.app.timers.is_registered(timer):
                bpy.app.timers.unregister(timer)
            for job in owned:
                release_video_preview(job.path)

    def deliver(context):
        try:
            if not state["finished"]:
                if alive():
                    callback(context, resolved(captured))
                elif on_cancel is not None:
                    on_cancel()
        finally:
            finish()

    def poll():
        if state["finished"]:
            return None
        if not alive():
            try:
                if on_cancel is not None:
                    on_cancel()
            finally:
                finish(from_timer=True)
            return None
        if not state["scheduled"] and all(job.future.done() for job in owned):
            try:
                for job in owned:
                    job.future.result()
                state["scheduled"] = True
                app.schedule_action(deliver)
            except Exception as error:
                from ..logger import logger
                from ..i18n import _T
                logger.exception("Video frame preparation failed")
                if on_error is not None:
                    on_error(error)
                else:
                    app.push_error_message(_T("Video preview is unavailable"))
                finish(from_timer=True)
                return None
        return 0.03

    _PENDING_TRANSFERS[id(state)] = (app, finish)
    try:
        if not owned:
            state["scheduled"] = True
            app.schedule_action(deliver)
        else:
            state["timer"] = poll
            bpy.app.timers.register(poll, first_interval=0.0)
    except Exception:
        finish()
        raise


def snapshot_video_preview(path: str, *, frame_index=0, timestamp=-1.0, preview_path="") -> str:
    """Adopt a completed still as an independent managed asset without decoding again."""
    from .asset_transfer import _snapshot_path

    if not preview_path or not video_preview_ready(preview_path):
        raise RuntimeError("Video preview must be prepared asynchronously")
    with _snapshot_path(".png") as output:
        shutil.copyfile(preview_path, output)
    return output
