"""Blender 内部输入法事件过滤。

Blender 把输入法组字事件 (EVT_IME_START=22 / EVT_IME_COMPOSITE=24 / EVT_IME_END=25)
派发给所有 modal 处理器, 但这几个值不在公开的 RNA Event.type 枚举里。任何读取
``event.type`` 的代码都会让 Blender 打印:

    bpy.rna | WARNING current value '24' matches no enum in 'Event', '(null)', 'type'

这是 C 层日志, Python 的 try/except 拦不住, 只能在读 ``event.type`` 之前直接从
wmEvent 结构读原始类型并跳过。wmEvent 开头是 ``next, prev`` 两个指针, 紧跟 short type。
"""
from __future__ import annotations

import ctypes

IME_EVENT_TYPES = frozenset({22, 24, 25})
_TYPE_OFFSET = 2 * ctypes.sizeof(ctypes.c_void_p)


def is_ime_event(event) -> bool:
    """事件是否为 Blender 内部输入法事件 (不触发 RNA 枚举警告)。"""
    try:
        return ctypes.c_short.from_address(event.as_pointer() + _TYPE_OFFSET).value in IME_EVENT_TYPES
    except Exception:
        return False
