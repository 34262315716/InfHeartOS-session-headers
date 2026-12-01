"""把 ImGui 请求的鼠标光标同步到 Blender 窗口 (纯逻辑, 不依赖 bpy / slimgui)。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

# 所有受支持 Blender 版本的 ``Window.cursor_set`` 都提供的光标名
BASE_CURSOR_NAMES = frozenset({
    "DEFAULT", "NONE", "WAIT", "CROSSHAIR", "MOVE_X", "MOVE_Y", "TEXT", "HAND",
    "SCROLL_X", "SCROLL_Y", "SCROLL_XY", "STOP",
})

# ImGui MouseCursor 名称 -> Blender 候选光标, 取当前版本支持的第一个。
# Blender 没有斜向缩放光标, 角落缩放退化为四向移动。
_CURSOR_CANDIDATES: dict[str, tuple[str, ...]] = {
    "NONE": ("NONE",),
    "ARROW": ("DEFAULT",),
    "TEXT_INPUT": ("TEXT",),
    "RESIZE_ALL": ("SCROLL_XY",),
    "RESIZE_NS": ("MOVE_Y",),
    "RESIZE_EW": ("MOVE_X",),
    "RESIZE_NESW": ("SCROLL_XY",),
    "RESIZE_NWSE": ("SCROLL_XY",),
    "HAND": ("HAND_POINT", "HAND"),
    "WAIT": ("WAIT",),
    "PROGRESS": ("WAIT",),
    "NOT_ALLOWED": ("STOP",),
}


def resolve_blender_cursor(imgui_cursor: str, available: frozenset[str]) -> str:
    """把 ImGui 光标名映射为当前 Blender 支持的光标名, 无对应时用 DEFAULT。"""
    for candidate in _CURSOR_CANDIDATES.get(imgui_cursor, ()):
        if candidate in available:
            return candidate
    return "DEFAULT"


@dataclass(frozen=True)
class CursorFrame:
    """一帧结束时与光标相关的输入。"""

    window_key: int  # Blender 窗口指针, 区分多窗口
    cursor: str  # 本帧 ImGui MouseCursor 名称
    hovered: bool  # 指针是否在本 App 的 ImGui 界面上 (或正被其拖拽)
    pointer: tuple[float, float]  # 本帧鼠标位置


class MouseCursorBridge:
    """每个 App 一份; 只在需要时给出要设置的 Blender 光标, None 表示不调用 cursor_set。

    Blender 在指针移动时会按区域 / 工具重设光标, 因此光标变化或指针移动后都要重新
    设置; 指针静止时跳过。同一窗口只有最近接管光标的 App 能在离开时恢复 DEFAULT,
    避免未被悬停的 App 覆盖正在使用的那个。DEFAULT 会被 Blender 替换成正在生效的
    modal 光标 (如数值拖拽隐藏、WAIT), 所以普通箭头不会打断这些场景。
    """

    _owners: ClassVar[dict[int, MouseCursorBridge]] = {}

    def __init__(self, available: frozenset[str]) -> None:
        self._available = available
        self._applied = ""
        self._pointer: tuple[float, float] | None = None

    @classmethod
    def reset_owners(cls) -> None:
        """清空窗口接管记录 (插件卸载 / 测试)。"""
        cls._owners.clear()

    def next_cursor(self, frame: CursorFrame) -> str | None:
        """返回本帧需要设置的 Blender 光标。"""
        if frame.hovered:
            return self._take(frame)
        return self.release(frame.window_key)

    def release(self, window_key: int) -> str | None:
        """放弃对窗口光标的接管; 若本 App 设置过非默认光标则返回 DEFAULT 以恢复一次。"""
        owned = self._owners.get(window_key) is self
        restore = owned and self._applied not in {"", "DEFAULT"}
        if owned:
            del self._owners[window_key]
        self._applied = ""
        self._pointer = None
        return "DEFAULT" if restore else None

    def _take(self, frame: CursorFrame) -> str | None:
        """悬停时接管窗口光标, 光标未变且指针未动时跳过。"""
        target = resolve_blender_cursor(frame.cursor, self._available)
        unchanged = (self._owners.get(frame.window_key) is self and target == self._applied
                     and frame.pointer == self._pointer)
        self._pointer = frame.pointer
        if unchanged:
            return None
        self._owners[frame.window_key] = self
        self._applied = target
        return target
