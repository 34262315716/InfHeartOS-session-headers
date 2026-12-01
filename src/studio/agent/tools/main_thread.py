"""主线程运行器: 把闭包派发到 Blender 主线程, 在工作线程等待结果。

仓库约定"后台线程不得直接触碰 bpy 数据"(见 src/timer.py), 所以所有
Blender 内工具的真实工作都要经 dispatcher 调度到主线程执行。本模块把
BlenderDevTools 原先内嵌的"派发 + 轮询等待 + cancel/超时"逻辑抽成独立的
MainThreadRunner, 供 BlenderDevTools 与 BlenderSceneTools 共用。

两种运行方式:
- run(): 一次派发、等一次结果 (普通工具)。
- run_deferred(): 主线程任务可以返回 DeferredJob 表示"启动了 Blender 后台
  job(如 INVOKE_DEFAULT 渲染)"; runner 随后按固定间隔把 job.check 重新派发到
  主线程, 直到得到结果 / 超时 / cancel。任何退出路径都会把 job.cleanup 派发
  到主线程执行一次, 用于恢复被临时改动的设置。

停止等待 (超时或 cancel) 时区分两种情况:
- 闭包还在队列里: 它被放弃, 永远不会再运行 (STATUS_TIMEOUT / STATUS_CANCELLED),
  调用方可以安全地重试。
- 闭包已在主线程执行: 主线程上的工作无法中断, 返回 STATUS_STILL_RUNNING;
  它结束时在主线程把 (status, payload) 交给调用方提供的 ``on_late`` 一次,
  调用方据此报告迟到结果, 而不是让模型把同一操作再做一遍。
  两种判定在同一把锁下互斥, 不会既放弃又执行。

设计约束:
- 默认 dispatcher 是 src/timer.py 的 Timer.put, 惰性导入 (timer 顶层 import
  bpy); 测试注入同步 dispatcher。
- 主线程闭包绝不把异常泄漏给 bpy timer: 捕获 BaseException 转成 traceback
  文本 (SystemExit 泄漏会终止 Blender); ``on_late`` 的异常同样被吞掉。
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

T = TypeVar("T")

Dispatcher = Callable[[Callable[[], None]], None]

# 等待主线程结果时的轮询间隔: 每 0.1s 检查一次 cancel。
MAIN_THREAD_POLL_SECONDS = 0.1
# DeferredJob 两次 check 之间的间隔。
DEFERRED_POLL_SECONDS = 0.25

STATUS_DONE = "done"
STATUS_ERROR = "error"
# 停止等待时闭包尚未开始: 它不会再运行。
STATUS_TIMEOUT = "timeout"
STATUS_CANCELLED = "cancelled"
# 停止等待时闭包已在主线程执行: 结果未知, 结束后交给 on_late。
STATUS_STILL_RUNNING = "still_running"
# run_deferred 启动的后台 job 在停止等待时仍在运行; 它的结果不再被跟踪。
STATUS_JOB_RUNNING = "job_running"


@dataclass(frozen=True)
class DeferredJob(Generic[T]):
    """主线程任务启动了后台 job, 需要轮询完成。

    check: 主线程调用; 返回 None 表示仍在进行, 返回结果表示完成。
    timeout_seconds: 从 job 启动起允许等待的总时长。
    cleanup: 主线程调用; 完成 / 超时 / 取消 / 异常任一路径都执行且只执行一次。
        None 表示没有需要恢复的状态。
    """

    check: Callable[[], T | None]
    timeout_seconds: float
    cleanup: Callable[[], None] | None = None


@dataclass
class _CallState:
    """One dispatched closure: whether it started, finished, was abandoned or reports late."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    started: bool = False
    finished: bool = False
    abandoned: bool = False
    late: bool = False
    started_at: float = 0.0
    finished_at: float = 0.0


class MainThreadRunner:
    """把任务派发到主线程并等待。"""

    context_guard_factory: Callable[[], Callable[[], bool]] | None = None
    # Optional (queued_seconds, ran_seconds) observer, called on the waiting thread.
    timing_observer: Callable[[float, float], None] | None = None

    def __init__(self, dispatcher: Dispatcher | None = None) -> None:
        """dispatcher 为 None 时使用 src/timer.py 的 Timer 队列 (惰性导入)。"""
        self._dispatcher = dispatcher

    # ------------------------------------------------------------------ 派发

    def dispatch(self, closure: Callable[[], None]) -> None:
        if self._dispatcher is not None:
            self._dispatcher(closure)
            return
        # 默认走插件的主线程 Timer 队列; 惰性导入, src/timer.py 顶层 import bpy。
        from ....timer import Timer

        Timer.put(closure)

    # ------------------------------------------------------------------ 一次性任务

    def run(
        self,
        task: Callable[[], T],
        cancel: threading.Event,
        timeout_seconds: float,
        *,
        context_guard: Callable[[], bool] | None = None,
        on_late: Callable[[str, T | str | None], None] | None = None,
    ) -> tuple[str, T | str | None]:
        """把 task 调度到主线程并等待完成。

        返回 (status, payload): status 为 STATUS_DONE / STATUS_ERROR /
        STATUS_TIMEOUT / STATUS_CANCELLED / STATUS_STILL_RUNNING; payload 在
        done 时是 task 的返回值, error 时是 traceback 文本, 其余为 None。task
        约定自行捕获业务异常, 这里的 error 只兜底意外崩溃。

        超时与取消只放弃尚未开始的 task; 已开始的 task 返回 STILL_RUNNING,
        结束时在主线程以 (STATUS_DONE, 返回值) 或 (STATUS_ERROR, traceback)
        调用一次 ``on_late``。
        """
        done = threading.Event()
        holder: dict[str, object] = {}
        state = _CallState()
        factory = type(self).context_guard_factory
        guard = context_guard or (factory() if factory is not None else None)

        def closure() -> None:
            try:
                if guard is not None and not guard():
                    holder["error"] = "The Blender project changed. Scene operations from the previous project are paused."
                    return
                with state.lock:
                    if cancel.is_set() or state.abandoned:
                        holder["cancelled"] = True
                        return
                    state.started = True
                    state.started_at = time.monotonic()
                holder["result"] = task()
            except BaseException:
                # 主线程闭包绝不能把异常泄漏给 bpy timer (会污染宿主日志,
                # SystemExit 甚至会终止 Blender)。
                holder["error"] = traceback.format_exc()
            finally:
                with state.lock:
                    state.finished = True
                    state.finished_at = time.monotonic()
                    late = state.late
                done.set()
                if late and on_late is not None:
                    try:
                        if "error" in holder:
                            on_late(STATUS_ERROR, str(holder["error"]))
                        else:
                            on_late(STATUS_DONE, holder.get("result"))  # type: ignore[arg-type]
                    except BaseException:
                        pass  # A late observer must never leak into the bpy timer.

        dispatched_at = time.monotonic()
        try:
            self.dispatch(closure)
        except Exception as exc:
            return STATUS_ERROR, f"Failed to submit to the Blender main thread: {exc}"
        deadline = dispatched_at + max(timeout_seconds, 0.0)
        while not done.wait(MAIN_THREAD_POLL_SECONDS):
            if not cancel.is_set() and time.monotonic() < deadline:
                continue
            with state.lock:
                if not state.finished:
                    if state.started:
                        state.late = True
                        return STATUS_STILL_RUNNING, None
                    state.abandoned = True
                    return (STATUS_CANCELLED if cancel.is_set() else STATUS_TIMEOUT), None
            break  # The closure finished at this boundary; report its actual result.
        observer = type(self).timing_observer
        if observer is not None and state.started:
            try:
                observer(state.started_at - dispatched_at, state.finished_at - state.started_at)
            except Exception:
                pass  # Measurement never changes a tool result.
        if "error" in holder:
            return STATUS_ERROR, str(holder["error"])
        if "cancelled" in holder:
            return STATUS_CANCELLED, None
        result = holder.get("result")
        return STATUS_DONE, result  # type: ignore[return-value]

    # ------------------------------------------------------------------ 后台 job

    def run_deferred(
        self,
        start: Callable[[], T | DeferredJob[T]],
        cancel: threading.Event,
        timeout_seconds: float,
        *,
        poll_seconds: float = DEFERRED_POLL_SECONDS,
        on_late: Callable[[str, T | str | None], None] | None = None,
    ) -> tuple[str, T | str | None]:
        """在主线程执行 start; 若它返回 DeferredJob 则轮询到完成。

        start 阶段的等待上限是 timeout_seconds; 轮询阶段的上限是
        job.timeout_seconds (从 job 返回时起算)。返回值语义与 run() 相同,
        done 时 payload 是 start 的直接返回值或 job.check 的非 None 结果。
        start 已开始后停止等待返回 STILL_RUNNING, 迟到结果交给 ``on_late``;
        job 已启动后停止等待返回 JOB_RUNNING, job 结果不再被跟踪。
        """
        factory = type(self).context_guard_factory
        cleanup_guard = factory() if factory is not None else None

        def late_start(status: str, payload: T | DeferredJob[T] | str | None) -> None:
            if not isinstance(payload, DeferredJob):
                if on_late is not None:
                    on_late(status, payload)
                return
            # The start finished after the caller stopped waiting and launched a
            # job nobody polls: restore its settings and report it as untracked.
            if payload.cleanup is not None:
                _run_cleanup_now(payload.cleanup, cleanup_guard)
            if on_late is not None:
                on_late(STATUS_JOB_RUNNING, None)

        status, payload = self.run(start, cancel, timeout_seconds, context_guard=cleanup_guard,
                                   on_late=late_start)
        if status != STATUS_DONE or not isinstance(payload, DeferredJob):
            return status, payload

        job: DeferredJob[T] = payload
        cleanup_done = False

        def run_cleanup() -> None:
            nonlocal cleanup_done
            if cleanup_done or job.cleanup is None:
                return
            cleanup_done = True
            cleanup = job.cleanup

            def closure() -> None:
                _run_cleanup_now(cleanup, cleanup_guard)

            try:
                self.dispatch(closure)
            except Exception:
                pass

        deadline = time.monotonic() + max(job.timeout_seconds, 0.0)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                run_cleanup()
                return STATUS_JOB_RUNNING, None
            check_status, check_payload = self.run(job.check, cancel, remaining, context_guard=cleanup_guard)
            if check_status in (STATUS_TIMEOUT, STATUS_CANCELLED, STATUS_STILL_RUNNING):
                # The job itself started already; only the progress check stopped.
                run_cleanup()
                return STATUS_JOB_RUNNING, None
            if check_status != STATUS_DONE:
                run_cleanup()
                return check_status, check_payload
            if check_payload is not None:
                run_cleanup()
                return STATUS_DONE, check_payload
            # 仍在进行: 等一个轮询间隔, 期间响应 cancel。
            if cancel.wait(min(poll_seconds, max(deadline - time.monotonic(), 0.0))):
                run_cleanup()
                return STATUS_JOB_RUNNING, None


def _run_cleanup_now(cleanup: Callable[[], None], guard: Callable[[], bool] | None) -> None:
    """Main thread only: restore temporary job state unless the project changed."""
    try:
        if guard is not None and not guard():
            return
        cleanup()
    except BaseException:
        # 清理失败不能影响已经确定的工具结果, 也不能泄漏给 timer。
        pass


__all__ = [
    "DEFERRED_POLL_SECONDS",
    "DeferredJob",
    "Dispatcher",
    "MAIN_THREAD_POLL_SECONDS",
    "MainThreadRunner",
    "STATUS_CANCELLED",
    "STATUS_DONE",
    "STATUS_ERROR",
    "STATUS_JOB_RUNNING",
    "STATUS_STILL_RUNNING",
    "STATUS_TIMEOUT",
]
