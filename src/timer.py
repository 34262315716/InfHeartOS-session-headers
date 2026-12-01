import traceback
import threading
import time
from queue import Empty, Queue
from typing import Any

import bpy

from .logger import logger


_DEFAULT_WAIT_TIMEOUT = object()


class Timer:
    timer_queue = Queue()
    stoped = False
    MAX_TASKS_PER_TICK = 10
    MAX_SECONDS_PER_TICK = 0.004
    TICK_INTERVAL_SECONDS = 1.0 / 60.0
    WAIT_TIMEOUT_SECONDS = 30.0
    _waiters: set[Queue] = set()
    _waiters_lock = threading.Lock()

    @classmethod
    def put(cls, delegate: Any):
        if cls.stoped:
            return
        cls.timer_queue.put(delegate)

    @classmethod
    def executor(cls, t):
        if isinstance(t, (list, tuple)):
            t[0](*t[1:])
        else:
            t()

    @classmethod
    def stop_added(cls):
        cls.stoped = True

    @classmethod
    def start_added(cls):
        cls.stoped = False

    @classmethod
    def run(cls):
        return cls.run_ex(cls.timer_queue)

    @classmethod
    def run_ex(cls, queue: Queue):
        started_at = time.perf_counter()
        processed = 0
        while processed < cls.MAX_TASKS_PER_TICK and time.perf_counter() - started_at < cls.MAX_SECONDS_PER_TICK:
            try:
                t = queue.get_nowait()
            except Empty:
                break
            try:
                cls.executor(t)
            except Exception as e:
                traceback.print_exc()
                logger.error("%s: %s", type(e).__name__, e)
            except KeyboardInterrupt:
                ...
            processed += 1
        # A busy queue must yield as well: immediate rescheduling can consume
        # the UI's time between batches when multiple workers publish results.
        return cls.TICK_INTERVAL_SECONDS

    @classmethod
    def clear(cls):
        while True:
            try:
                cls.timer_queue.get_nowait()
            except Empty:
                break
        with cls._waiters_lock:
            waiters = tuple(cls._waiters)
        for waiter in waiters:
            waiter.put(RuntimeError("Blender main-thread timer stopped"))

    @classmethod
    def wait_run(cls, func, timeout: float | None | object = _DEFAULT_WAIT_TIMEOUT):
        wait_timeout = (
            cls.WAIT_TIMEOUT_SECONDS
            if timeout is _DEFAULT_WAIT_TIMEOUT
            else timeout
        )

        def wrap(*args, **kwargs):
            if threading.current_thread() is threading.main_thread():
                return func(*args, **kwargs)
            if cls.stoped:
                raise RuntimeError("Blender main-thread timer is stopped")
            q = Queue()
            expired = threading.Event()

            def wrap_job(q):
                if expired.is_set():
                    return
                try:
                    res = func(*args, **kwargs)
                    q.put(res)
                except Exception as e:
                    q.put(e)

            with cls._waiters_lock:
                cls._waiters.add(q)
            try:
                cls.put((wrap_job, q))
                try:
                    res = q.get(timeout=wait_timeout)
                except Empty as exc:
                    expired.set()
                    raise TimeoutError(f"Timed out waiting for main-thread call: {func.__name__}") from exc
            finally:
                with cls._waiters_lock:
                    cls._waiters.discard(q)
            if isinstance(res, Exception):
                raise res
            return res

        return wrap

    @classmethod
    def reg(cls):
        cls.start_added()
        bpy.app.timers.register(cls.run, persistent=True)

    @classmethod
    def unreg(cls):
        cls.stop_added()
        cls.clear()
        try:
            bpy.app.timers.unregister(cls.run)
        except Exception:
            ...


def privacy():
    from .preferences.privacy import collect_info, privacy_tips_popup
    collect_info()
    privacy_tips_popup()


def check_update():
    from .online_update_addon import UpdateService
    from .utils import get_pref
    pref = get_pref()
    pref.expand_update_log = False # 默认不要展开更新日志
    if pref.auto_check_updates:
        # Only refresh state; Studio presents a newer release when it opens.
        UpdateService.update_addon_version_info(True)


def check_failed_task():
    interval = 5.0
    # Native edits belong to their originating scene, even after switching scenes.
    for scene in bpy.data.scenes:
        if aii := getattr(scene, "blender_ai_studio_property", None):
            if t := aii.check_all_failed():
                interval = min(interval, t)
    return interval


def register():
    Timer.reg()
    bpy.app.timers.register(privacy, first_interval=0.5)  # 只在第一次启动时执行
    bpy.app.timers.register(check_update, first_interval=1)  # 只在第一次启动时执行
    bpy.app.timers.register(check_failed_task, first_interval=0.1, persistent=True)


def unregister():
    Timer.unreg()
    for callback in (privacy, check_update, check_failed_task):
        if bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)
