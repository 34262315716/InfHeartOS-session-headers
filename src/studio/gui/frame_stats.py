"""每帧绘制量计数器 — 零依赖, 供 paint/renderer 热路径计数, profiler overlay 展示。

设计约束:
  - 不能放进 profiler 包: profiler/__init__ 会经 overlay.py 反向 import gui.widgets,
    对 gui.paint 形成循环 import。本模块不 import 任何东西。
  - 关闭时开销必须接近零: 调用点直接读模块级 ``ENABLED`` 布尔, 不走函数调用。
  - 计数按帧轮换: App 每帧开始时调 begin_frame(), 展示层读上一帧的完整快照。
"""

from __future__ import annotations

from collections import defaultdict

ENABLED = False

_current: dict[str, int] = defaultdict(int)
_last: dict[str, int] = {}


def set_enabled(value: bool) -> None:
    global ENABLED
    ENABLED = bool(value)


def count(key: str, n: int = 1) -> None:
    """累加一个计数。仅在 ENABLED 时被调用点调用。"""
    _current[key] += n


def begin_frame() -> None:
    """轮换计数缓冲: 当前帧归零, 上一帧成为可读快照。"""
    global _current, _last
    _last = _current
    _current = defaultdict(int)


def last_frame() -> dict[str, int]:
    """上一帧的完整计数快照(帧中途读取会缺尾部, 展示层应读快照)。"""
    return _last
