import weakref
from abc import ABC, abstractmethod
from typing import Optional, Callable, Any, Tuple


# (imgui_x, imgui_y, line_height, region_x, region_y, region_height)
ImguiInputPos = Tuple[float, float, float, int, int, int]


class IMEManager(ABC):
    """输入法管理器抽象基类。

    同一进程内可能存在多个 imgui App 实例, 但平台 IME 只有一个;
    本类统一负责:
    1) 所有权仲裁 (acquire/release/is_owned_by) — 同一时刻只允许一个 owner 持有 IME;
    2) 输入位置缓存 (按 owner) — owner 上报新位置时自动缓存, owner 切换时自动用新
       owner 的最后已知位置把 OS 候选窗拉回来。

    平台子类只需实现 enable_ime/disable_ime 与 _set_composition_imgui_position_impl;
    不要重写 set_composition_imgui_position 本身, 否则会绕过位置缓存。
    """

    def __init__(self):
        self.composition_string = ""
        self.composition_callback: Optional[Callable] = None
        self.commit_callback: Optional[Callable] = None
        self._owner: Optional[Any] = None
        # 按 owner 缓存最后一次上报的输入位置。
        # WeakKeyDictionary 保证 owner 销毁后条目自动清理, 不会因 IME 缓存而拖死引用。
        self._positions: "weakref.WeakKeyDictionary[Any, ImguiInputPos]" = weakref.WeakKeyDictionary()

    @abstractmethod
    def enable_ime(self) -> bool:
        """启用输入法"""
        pass

    @abstractmethod
    def disable_ime(self) -> bool:
        """禁用输入法"""
        pass

    # ---------------- 所有权仲裁 ----------------

    def acquire(self, owner: Any) -> None:
        """请求成为 IME 唯一持有者。

        - 同一 owner 重复调用是 no-op。
        - 换 owner 时自动 enable_ime; 同时如果新 owner 之前留过位置缓存, 立即把候选窗
          拉到该位置 (修复: imgui PlatformImeData memcmp 优化下不会重发 set_ime_data_fn,
          owner 切回时不主动 repush 候选窗会停在前 owner 处)。
        - 旧 owner 不需要被通知: is_owned_by 已守住所有读取路径, 它的位置缓存留在
          _positions 里, 等下次 acquire 回来时复用。
        """
        if self._owner is owner:
            return
        self._owner = owner
        self.enable_ime()
        last = self._positions.get(owner)
        if last is not None:
            self._set_composition_imgui_position_impl(*last)

    def pointer_over_own_window(self) -> bool:
        return True

    def host_window_active(self) -> bool:
        """宿主进程窗口是否已回到前台; 平台无法判定时返回 False, 由键盘事件兜底恢复。"""
        return False

    def release(self, owner: Any) -> None:
        """释放所有权。非 owner 调用是 no-op, 因此可以幂等地写在 shutdown 等清理路径里。

        位置缓存不在这里清: WeakKeyDictionary 会随 owner 销毁自动回收; 而 owner 还活着
        时保留缓存, 是为了下次重新 acquire 能立即把候选窗拉回来。
        """
        if self._owner is not owner:
            return
        self._owner = None
        # 失去焦点时丢弃未提交的组字串, 防止残留组字状态吞掉之后的按键 (卡输入法)
        try:
            self.cancel_composition()
        except Exception:
            pass
        self.disable_ime()

    def is_owned_by(self, owner: Any) -> bool:
        return self._owner is owner

    # ---------------- 位置上报 / 重推 ----------------

    def set_composition_imgui_position(
        self,
        imgui_x: float,
        imgui_y: float,
        line_height: float,
        region_x: int,
        region_y: int,
        region_height: int,
    ) -> None:
        """App 在 imgui EndFrame 推送 IME 数据时调用。

        坐标语义: region 像素 (左上原点), 调用方需要先把 imgui logical 坐标乘以
        screen_scale。子类不要重写本方法, 应重写 _set_composition_imgui_position_impl;
        本方法的职责是「按 owner 缓存 + 委派给平台实现」。
        """
        pos: ImguiInputPos = (imgui_x, imgui_y, line_height, region_x, region_y, region_height)
        if self._owner is not None:
            self._positions[self._owner] = pos
        self._set_composition_imgui_position_impl(*pos)

    def repush_last_position(self) -> None:
        """用当前 owner 的最后已知位置再 push 一次平台 IME。

        给 EndFrame 后的补刷使用 (poll_ime_post_render): 弥补 imgui PlatformImeData
        memcmp 不重发, 以及部分 Windows IMM 第一下组字仍用上一帧 RECT 的漏帧。
        """
        if self._owner is None:
            return
        last = self._positions.get(self._owner)
        if last is None:
            return
        self._set_composition_imgui_position_impl(*last)

    # ---------------- 其他平台钩子 ----------------

    def is_composing(self) -> bool:
        """是否正在输入"""
        return False

    def set_commit_callback(self, callback):
        """设置输入回调函数"""
        pass

    def cancel_composition(self) -> None:
        """丢弃当前组字串; 默认 no-op。"""
        pass

    def refresh_input_method(self):
        """重置类操作: 先禁后启, 强制刷新 IME 状态。Windows 实现是 disable+sleep+enable,
        不能在每帧调用; mac 没必要做这个动作 (Cocoa 上 IME 上下文随窗口生命周期管理)。"""
        pass

    def tick_steady_state(self):
        """每帧稳态守护钩子, 默认 no-op。

        macOS 在这里 reclaim firstResponder (Blender 的 contentView 会在
        mouseDown: 抢走); Windows 不需要 —— IMM 上下文是按 hwnd 关联的, 不会
        被偷, 因此保持默认空实现, 调用方每帧调用是安全的。
        """
        pass

    @abstractmethod
    def get_composition_string(self) -> str:
        """获取当前组字串"""
        pass

    def get_result_string(self) -> str:
        """获取当前结果串"""
        pass

    @abstractmethod
    def set_composition_position(self, x: int, y: int):
        """设置候选窗口位置"""
        pass

    def _set_composition_imgui_position_impl(
        self,
        imgui_x: float,
        imgui_y: float,
        line_height: float,
        region_x: int,
        region_y: int,
        region_height: int,
    ) -> None:
        """平台子类重写。Linux / 占位实现为空操作。"""
        return

    def cleanup(self):
        """清空输入法状态"""
        pass
