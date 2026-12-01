"""便捷接口 — 装饰器 / 上下文管理器，零依赖于外部框架。"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import Callable, TypeVar, Any

from .core import Profiler
from .record import ProfileSession

F = TypeVar("F", bound=Callable[..., Any])


# ------------------------------------------------------------------
# 装饰器
# ------------------------------------------------------------------


def profile(name: str | None = None, *, profiler: Profiler | None = None) -> Callable[[F], F]:
    """装饰器 — 自动对函数计时。

    用法::

        @profile()
        def expensive_func(): ...

        @profile("custom_name")
        def another_func(): ...
    """

    def decorator(func: F) -> F:
        label = name or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            p = profiler or Profiler.get()
            if not p.enabled:
                return func(*args, **kwargs)
            p.begin(label, module=func.__module__)
            try:
                return func(*args, **kwargs)
            finally:
                p.end()

        return wrapper  # type: ignore[return-value]

    return decorator


# ------------------------------------------------------------------
# 上下文管理器
# ------------------------------------------------------------------


@contextmanager
def profile_scope(name: str, *, profiler: Profiler | None = None, **meta):
    """上下文管理器 — 对代码块计时。

    用法::

        with profile_scope("load_textures"):
            load_all_textures()
    """
    p = profiler or Profiler.get()
    if not p.enabled:
        yield None
        return
    p.begin(name, **meta)
    try:
        yield p
    finally:
        p.end()


@contextmanager
def profile_frame(name: str, *, profiler: Profiler | None = None):
    """帧级别上下文管理器 — 自动创建/结束 session。

    用法::

        with profile_frame("handler_draw") as session:
            with profile_scope("update"):
                do_update()
            with profile_scope("render"):
                do_render()
        # session 结束后可通过 profiler.last_session 获取数据
    """
    p = profiler or Profiler.get()
    if not p.enabled:
        yield None
        return
    p.begin_session(name)
    try:
        yield p
    finally:
        p.end_session()


# ------------------------------------------------------------------
# 平铺版本(begin/end 配对，不改变缩进)
# ------------------------------------------------------------------


def scope_begin(name: str, *, profiler: Profiler | None = None, **meta) -> None:
    """开始一个计时区间(平铺版本)。

    用法::

        scope_begin("handler_update")
        self.handler_update()
        scope_end()
    """
    p = profiler or Profiler.get()
    p.begin(name, **meta)


def scope_end(*, profiler: Profiler | None = None) -> None:
    """结束最近一个 scope_begin() 开启的区间。"""
    p = profiler or Profiler.get()
    p.end()


def frame_begin(name: str, *, profiler: Profiler | None = None) -> None:
    """开始一个帧级别 session(平铺版本)。

    用法::

        frame_begin("app_draw")
        do_stuff()
        frame_end()
    """
    p = profiler or Profiler.get()
    p.begin_session(name)


def frame_end(*, profiler: Profiler | None = None) -> ProfileSession | None:
    """结束当前帧 session。"""
    p = profiler or Profiler.get()
    return p.end_session()
