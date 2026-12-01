import time
import ctypes
from ctypes import wintypes, Structure, byref, windll, CFUNCTYPE, POINTER, c_int, c_void_p, c_longlong

from typing import Callable, Optional
from collections import deque
from .ime import IMEManager

# Windows 常量
IACE_DEFAULT = 0x0010
GCS_COMPSTR = 0x0008  # 获取当前的组合字符串, 正在编辑但未确认的字符串(用户正在输入的内容)
GCS_RESULTSTR = 0x0800  # 获取结果字符串, 用户确认完成输入后的最终字符串
WM_IME_COMPOSITION = 0x010F
WM_IME_STARTCOMPOSITION = 0x010D
WM_IME_ENDCOMPOSITION = 0x010E
WM_CHAR = 0x0102
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
VK_PACKET = 0xE7
PM_REMOVE = 0x0001
# 同一结果串在没有新按键/新组字时再次出现, 视为同一次提交的重复通知
RESULT_REPEAT_WINDOW_S = 1.0
# 结果串上屏后输入法补发的 WM_CHAR 在这段时间内到达, 属于同一次提交
RESULT_ECHO_WINDOW_S = 0.25
CFS_POINT = 0x0002
CFS_FORCE_POSITION = 0x0020
CFS_EXCLUDE = 0x0080
NI_COMPOSITIONSTR = 0x0015
CPS_CANCEL = 0x0004
# 候选框与输入行之间的留白 (像素); ImGui 行高不含行距, 贴边时候选框会压住文字下沿
CANDIDATE_GAP_PX = 6
WH_GETMESSAGE = 3
WH_CALLWNDPROC = 4

# 类型定义
LRESULT = c_longlong
HHOOK = c_void_p

# MSG 结构体


class MSG(Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


class COMPOSITIONFORM(Structure):
    """IME 组合窗口位置结构"""

    _fields_ = [
        ("dwStyle", wintypes.DWORD),
        ("ptCurrentPos", wintypes.POINT),
        ("rcArea", wintypes.RECT),
    ]


class CWPSTRUCT(Structure):
    """WH_CALLWNDPROC 钩子的 lParam, 字段顺序与 MSG 不同, 不能混用。"""

    _fields_ = [
        ("lParam", wintypes.LPARAM),
        ("wParam", wintypes.WPARAM),
        ("message", wintypes.UINT),
        ("hwnd", wintypes.HWND),
    ]


class CANDIDATEFORM(Structure):
    """IME 候选窗口位置结构"""

    _fields_ = [
        ("dwIndex", wintypes.DWORD),
        ("dwStyle", wintypes.DWORD),
        ("ptCurrentPos", wintypes.POINT),
        ("rcArea", wintypes.RECT),
    ]


# 消息钩子回调函数类型
HOOKPROC = CFUNCTYPE(c_void_p, c_int, c_void_p, c_void_p)


class WindowsIMEManager(IMEManager):
    def __init__(self):
        super().__init__()

        self.imm32 = None
        self.user32 = None
        try:
            self.imm32 = windll.imm32
            self.user32 = windll.user32

            # 设置 CallNextHookEx 的参数类型
            self.user32.CallNextHookEx.argtypes = [
                HHOOK,  # hhk
                c_int,  # nCode
                wintypes.WPARAM,  # wParam
                wintypes.LPARAM,  # lParam
            ]
            self.user32.CallNextHookEx.restype = LRESULT
            self.user32.CreateCaret.argtypes = [wintypes.HWND, wintypes.HBITMAP, c_int, c_int]
            self.user32.CreateCaret.restype = wintypes.BOOL
            self.user32.SetCaretPos.argtypes = [c_int, c_int]
            self.user32.SetCaretPos.restype = wintypes.BOOL
            self.user32.DestroyCaret.argtypes = []
            self.user32.DestroyCaret.restype = wintypes.BOOL
            self._tick_count = windll.kernel32.GetTickCount
            self._tick_count.restype = wintypes.DWORD

        except Exception:
            raise RuntimeError("无法加载 Windows IMM32/User32 DLL")

        self._initialized = False
        self._ime_enabled = False
        self._hwnd = None
        self._enabled_hwnd = 0  # 最近一次启用输入法时的前台窗口, 即正在输入的宿主窗口

        # 消息钩子相关
        self._hook_handle = None
        self._hook_callback = None  # 保持引用防止被回收
        self._callwndproc_hook_handle = None
        self._callwndproc_hook_callback = None

        # 内部输入缓冲队列
        self._input_queue: deque = deque(maxlen=100)  # 最多缓存100个输入

        # 输入法状态追踪
        self._composition_active = False  # 是否正在组字
        self._last_commit: tuple[str, float] = ("", 0.0)  # 结果串去重
        # 上次上屏后是否出现过新输入 (按键/组字开始); 没有时同一结果串只是重复通知
        self._input_since_commit = True
        self._commit_tick = 0  # 上屏时的 GetTickCount, 与 MSG.time 同一时钟
        self._packet_pending = False  # SendInput(VK_PACKET) 之后的 WM_CHAR 是外部注入的 Unicode 文本
        self._high_surrogate = ""
        self._caret: tuple[int, int] | None = None  # (hwnd, height); 给语音输入等外部程序判定可编辑

    def _get_foreground_window(self) -> int:
        """获取前台窗口句柄"""
        return self.user32.GetForegroundWindow()

    def _handle_composition_message(self, lparam: int) -> None:
        """WM_IME_COMPOSITION 的统一处理; GETMESSAGE 与 CALLWNDPROC 两个钩子都会调用。

        键盘选字通常走 PostMessage (GETMESSAGE 钩子可见); 鼠标点候选框选字时输入法
        多用 SendMessage, 只有 CALLWNDPROC 钩子能看到。结果串按内容+时间去重,
        同一次提交被两个钩子同时看到也只上屏一次。
        """
        hwnd = self._get_foreground_window() or self._hwnd
        composition = self._get_composition_string_from_ime(hwnd)
        if lparam & GCS_RESULTSTR:
            res = self._get_result_string_from_ime(hwnd)
            now = time.monotonic()
            # 结果串在下一次组字前一直可读; 部分输入法 (如 Chatterfly) 选字后还会再发一条
            # 带 GCS_RESULTSTR 的通知。没有新输入就再次读到同一串, 不再上屏。
            repeated = res == self._last_commit[0]
            duplicate = (repeated and not self._input_since_commit
                         and now - self._last_commit[1] < RESULT_REPEAT_WINDOW_S)
            # 上屏后直接按标点键: 输入法开新一轮组字时先发一条 RESULTSTR|COMPSTR 且组字串为空的通知,
            # 读到的是上一轮残留的结果串; 真正的新结果不带 GCS_COMPSTR, 或仍有剩余组字。
            stale = repeated and bool(lparam & GCS_COMPSTR) and not composition
            if res and not duplicate and not stale:
                self._last_commit = (res, now)
                self._commit_tick = int(self._tick_count())
                self._input_since_commit = False
                self._enqueue_input(res)
        self.composition_string = composition
        if self.composition_string:
            # 长句分段上屏: 剩余拼音仍在组字, 下一段即使与上一段相同也是新提交
            self._input_since_commit = True

    def _begin_composition(self) -> None:
        self._composition_active = True
        self._input_since_commit = True

    def _end_composition(self) -> None:
        self._composition_active = False
        self.composition_string = ""

    def _update_ime_info(self):
        res = self._get_result_string_from_ime(self._hwnd)
        comp = self._get_composition_string_from_ime(self._hwnd)
        # 组字串 (如拼音) 由 UI 自行绘制; 现代 TSF 输入法默认不显示自己的组字窗
        self.composition_string = comp if self._composition_active else ""
        if res:
            self._push_input(res)
        if comp and not self._composition_active:
            self._push_input(comp)

    def _message_hook_proc(self, nCode: int, wParam, lParam) -> int:
        """消息钩子回调函数"""
        # GHOST 先 PeekMessage(PM_NOREMOVE) 探测再 PM_REMOVE 取出, 钩子对同一条消息会被调用两次;
        # 只处理真正取出的那一次, 否则结果串和字符都会重复上屏。
        if self._ime_enabled and nCode >= 0 and lParam and (int(wParam or 0) & PM_REMOVE):
            # 获取消息结构
            msg = ctypes.cast(lParam, POINTER(MSG)).contents

            # 处理 IME 组合消息
            if msg.message == WM_IME_STARTCOMPOSITION:
                self._begin_composition()
            elif msg.message == WM_IME_COMPOSITION:
                if self._get_composition_string_from_ime(self._hwnd):
                    self._begin_composition()
                self._handle_composition_message(int(msg.lParam or 0))
            elif msg.message == WM_IME_ENDCOMPOSITION:
                self._end_composition()

            elif msg.message in (WM_KEYDOWN, WM_SYSKEYDOWN):
                # 逗号等标点键会直接让输入法上屏 "文字，", 这个按键在上屏之后才被取出,
                # 但投递时间早于上屏; 只有上屏之后才按下的键才算新输入。
                if ((int(msg.time) - self._commit_tick) & 0xFFFFFFFF) in range(1, 0x80000000):
                    self._input_since_commit = True
                self._packet_pending = int(msg.wParam or 0) == VK_PACKET
            elif msg.message == WM_CHAR:
                self._handle_char(int(msg.wParam or 0))
        return self.user32.CallNextHookEx(
            None,
            nCode,
            wintypes.WPARAM(wParam if wParam is not None else 0),
            wintypes.LPARAM(lParam if lParam is not None else 0),
        )

    def _handle_char(self, code: int) -> None:
        """WM_CHAR: ASCII 直接输入; 非 ASCII 只接受 SendInput(VK_PACKET) 注入的文本 (语音输入)。

        输入法结果串的 WM_CHAR 不带 VK_PACKET, 已经通过 GCS_RESULTSTR 上屏, 这里不能再收。
        """
        packet, self._packet_pending = self._packet_pending, False
        commit, committed_at = self._last_commit
        echo = chr(code) in commit and time.monotonic() - committed_at < RESULT_ECHO_WINDOW_S
        if self.composition_string or echo:
            # 组字中或刚上屏结果串的回显字符: 文本已经由 GCS_RESULTSTR 上屏
            self._high_surrogate = ""
            return
        if packet and 0xD800 <= code < 0xDC00:
            self._high_surrogate = chr(code)
            self._packet_pending = True
            return
        if packet and 0xDC00 <= code < 0xE000:
            pair, self._high_surrogate = self._high_surrogate, ""
            if pair:
                self._enqueue_input((pair + chr(code)).encode("utf-16-le", "surrogatepass").decode("utf-16-le"))
            return
        self._high_surrogate = ""
        char = chr(code)
        if (packet or code < 128) and char.isprintable():
            self._enqueue_input(char)

    def _sync_caret(self, hwnd: int, x: int, y: int, height: int) -> None:
        """在输入光标处放一个隐藏的 Win32 caret。

        语音输入 (Chatterfly 等) 先看 GUI 线程有没有 caret 来判断目标可编辑, 没有就丢弃文本;
        ImGui 自绘输入框本身没有 caret。
        """
        height = max(1, int(height))
        if self._caret != (hwnd, height):
            if not self.user32.CreateCaret(hwnd, None, 1, height):
                self._caret = None
                return
            self._caret = (hwnd, height)
        self.user32.SetCaretPos(int(x), int(y))

    def _destroy_caret(self) -> None:
        if self._caret is not None:
            self.user32.DestroyCaret()
            self._caret = None

    def _callwndproc_hook_proc(self, nCode: int, wParam, lParam) -> int:
        """WH_CALLWNDPROC: 捕获 SendMessage 投递的组字消息 (鼠标点选候选字走这条路)。

        结果串与 GETMESSAGE 路径共用 _handle_composition_message, 按内容+时间去重。
        """
        if self._ime_enabled and nCode >= 0 and lParam:
            cwp = ctypes.cast(lParam, POINTER(CWPSTRUCT)).contents
            if cwp.message == WM_IME_STARTCOMPOSITION:
                self._begin_composition()
            elif cwp.message == WM_IME_COMPOSITION:
                self._handle_composition_message(int(cwp.lParam or 0))
            elif cwp.message == WM_IME_ENDCOMPOSITION:
                self._end_composition()
        return self.user32.CallNextHookEx(
            None,
            nCode,
            wintypes.WPARAM(wParam if wParam is not None else 0),
            wintypes.LPARAM(lParam if lParam is not None else 0),
        )

    def _get_result_string_from_ime(self, hwnd: int) -> str:
        """从 IME 上下文获取结果字符串"""
        return self._get_string(hwnd, GCS_RESULTSTR)

    def _get_composition_string_from_ime(self, hwnd: int) -> str:
        """从 IME 上下文获取组合字符串"""
        return self._get_string(hwnd, GCS_COMPSTR)

    def _get_string(self, hwnd, stype: int) -> str:
        himc = self.imm32.ImmGetContext(hwnd)
        if not himc:
            return ""

        try:
            length = self.imm32.ImmGetCompositionStringW(himc, stype, None, 0)
            if length <= 0:
                return ""

            buffer = ctypes.create_unicode_buffer(length // 2 + 1)
            actual_length = self.imm32.ImmGetCompositionStringW(himc, stype, buffer, length)

            if actual_length > 0:
                return buffer.value
            return ""
        finally:
            self.imm32.ImmReleaseContext(hwnd, himc)

    def _initialize_if_needed(self) -> bool:
        """按需初始化 IME 上下文"""
        if self._initialized:
            return True

        self._hwnd = self._get_foreground_window()
        if not self._hwnd:
            return False

        self._initialized = True

        return self._initialized

    def is_composing(self) -> bool:
        # 以 IMM 中实际存在组字串为准; 钩子在 Blender 下可能收不到 START/END,
        # 只看标志位会卡在 True, 导致所有按键 (含 Ctrl+C/X/V) 被清空。
        return bool(self.get_composition_string())

    def enable_ime(self) -> bool:
        """启用输入法"""
        # 自动安装钩子
        if not self._hook_handle:
            self.install_message_hook()

        if not self._initialize_if_needed():
            return False

        hwnd = self._get_foreground_window()

        try:
            # 将输入法上下文恢复为默认上下文，即可重新启用输入法
            # 重新启用输入法后，输入法的输入模式(如：英文/中文...)将保持输入法停用前的状态
            self.imm32.ImmAssociateContextEx(hwnd, None, IACE_DEFAULT)

            self._ime_enabled = True
            self._enabled_hwnd = int(hwnd or 0)

            return True
        except Exception:
            return False

    def disable_ime(self) -> bool:
        """禁用输入法"""
        if not self._initialized:
            return False

        hwnd = self._get_foreground_window()

        try:
            # 停用输入法需要将输入法上下文设为空
            self.imm32.ImmAssociateContext(hwnd, None)

            self._ime_enabled = False
            self._destroy_caret()

            return True
        except Exception:
            return False

    def get_composition_string(self) -> str:
        """获取当前组字串(输入过程中的预览文本, 如拼音)。

        直接查询 IMM 上下文, 不依赖钩子是否收到 WM_IME_STARTCOMPOSITION:
        Blender(GHOST) 的 TSF 输入法在部分版本下不会把组字消息送进钩子。
        """
        if not self._ime_enabled:
            return ""
        hwnd = self._get_foreground_window()
        if not hwnd:
            return ""
        try:
            comp = self._get_composition_string_from_ime(hwnd)
            return comp or (self.composition_string if self._composition_active else "")
        except Exception:
            return self.composition_string if self._composition_active else ""

    def get_result_string(self, consume: bool = True) -> str:
        """获取结果字符串(确认输入的文本)

        通过内部队列获取输入,每次调用返回一个输入字符串

        Args:
            consume: 是否消费该文本,默认为 True

        Returns:
            输入的文本,如果队列为空则返回空字符串
        """
        return self._dequeue_input(consume)

    def _push_input(self, result: str):
        if not self._input_queue or self._input_queue[-1] != result:
            self._enqueue_input(result)

    def _enqueue_input(self, result: str):
        self._input_queue.append(result)
        if self.commit_callback:
            self.commit_callback(result)

    def _dequeue_input(self, consume: bool = True) -> str:
        if not self._input_queue:
            return ""

        if consume:
            return self._input_queue.popleft()
        else:
            return self._input_queue[0]

    def set_composition_position(self, x: int, y: int, line_height: int = 0):
        """设置候选窗口位置 (客户区坐标, top-left 原点, 像素)。

        用 CFS_FORCE_POSITION 而非 CFS_POINT —— 后者只是"建议"性质, 不少 IME
        (尤其切英文字典或长 idle 后) 会忽略, 从而把候选窗放到默认位置 (常见是
        屏幕左上 / hwnd 左上); ImGui 自带的默认 Win32 backend 用的也是 FORCE。

        注意: 这里**不**门控 self._initialized。ImGui 的 platform_set_ime_data_fn
        在用户首次点击输入框那一帧就会回调, 而 enable_ime 要下一帧才会执行
        (refresh_ime_status 在 process_inputs 里), 此时 _initialized 还是 False。
        如果在这里 short-circuit, 第一次的位置就丢了, 而 ImGui 仅在 PlatformImeData
        变化时才回调, 后续光标静止就再也不补一次, 候选窗只能落在默认位置 (左上),
        直到下一次 want_visible 边沿翻转才"看起来正确"。Windows 顶级窗口默认
        都有 IMM 关联, 直接 ImmGetContext 即可, 不依赖我们的初始化状态。
        """
        hwnd = self._get_foreground_window()
        if not hwnd:
            return
        himc = self.imm32.ImmGetContext(hwnd)
        if not himc:
            return

        try:
            comp_form = COMPOSITIONFORM()
            comp_form.dwStyle = CFS_FORCE_POSITION
            comp_form.ptCurrentPos.x = int(x)
            comp_form.ptCurrentPos.y = int(y)

            self.imm32.ImmSetCompositionWindow(himc, byref(comp_form))

            # 微软拼音/搜狗等 TSF 输入法按候选窗位置摆放候选框, 只设组字窗不生效。
            # CFS_EXCLUDE 让候选框避开当前输入行, 贴在行下方 (空间不够时翻到上方)。
            line_height = max(1, int(line_height))
            gap = CANDIDATE_GAP_PX
            cand_form = CANDIDATEFORM()
            cand_form.dwIndex = 0
            cand_form.dwStyle = CFS_EXCLUDE
            cand_form.ptCurrentPos.x = int(x)
            cand_form.ptCurrentPos.y = int(y) + gap
            cand_form.rcArea.left = int(x)
            cand_form.rcArea.top = int(y) - line_height
            cand_form.rcArea.right = int(x) + 1
            cand_form.rcArea.bottom = int(y) + gap
            self.imm32.ImmSetCandidateWindow(himc, byref(cand_form))
        finally:
            self.imm32.ImmReleaseContext(hwnd, himc)

    def _set_composition_imgui_position_impl(
        self,
        imgui_x: float,
        imgui_y: float,
        line_height: float,
        region_x: int,
        region_y: int,
        region_height: int,
    ) -> None:
        """把 ImGui 给到的输入光标坐标 (region 像素, 左上原点) 翻成 Win32 客户区
        坐标 (top-left 原点, 像素) 并写到 IMM 候选窗。

        Blender region.x/.y 是相对于 hwnd 客户区的 bottom-left 偏移 (GHOST 沿用
        OpenGL 风格); Win32 IMM 用 top-left, 所以需要拿 GetClientRect 的 height
        做 Y 翻转。

        前提: 调用方 (App._on_imgui_ime_data) 已经把 ImGui logical 坐标 × screen_scale
        换成 region 像素了。AppHud 用 ui_pre_scale * ui_scale 把 display_size 缩成
        logical, 这一步必须在外面做完, 否则 ui_pre_scale != 1 时位置会偏。

        候选窗显示在传入坐标的"下方", 所以传 baseline = imgui_y + line_height,
        与 macOS 端语义保持一致。

        不门控 self._initialized: ImGui 的 PlatformImeData 回调在 enable_ime 之前
        那一帧就触发, 此时 _initialized=False, 一旦 short-circuit 第一次位置就丢
        且 ImGui 不会主动重发 (它只在 ime_data 改变时回调)。
        """
        try:
            hwnd = self._get_foreground_window()
            if not hwnd:
                return

            rc = wintypes.RECT()
            if not self.user32.GetClientRect(hwnd, byref(rc)):
                return
            client_height = int(rc.bottom) - int(rc.top)

            region_top_from_top = client_height - (int(region_y) + int(region_height))

            client_x = int(region_x) + int(imgui_x)
            client_y = region_top_from_top + int(imgui_y) + int(line_height)

            self.set_composition_position(client_x, client_y, int(line_height))
            if self._ime_enabled:
                self._sync_caret(hwnd, client_x, client_y - int(line_height), int(line_height))
        except Exception:
            pass

    def host_window_active(self) -> bool:
        """Alt+Tab 切回后, 之前输入所在的窗口是否重新成为前台窗口。"""
        hwnd = self._get_foreground_window()
        return bool(hwnd and self._enabled_hwnd and int(hwnd) == self._enabled_hwnd)

    def pointer_over_own_window(self) -> bool:
        """鼠标是否在 Blender 主窗口 (含子窗口) 上; 落在输入法候选框上时为 False。"""
        hwnd = self._get_foreground_window()
        if not hwnd:
            return False
        pt = wintypes.POINT()
        if not self.user32.GetCursorPos(byref(pt)):
            return True
        self.user32.WindowFromPoint.argtypes = [wintypes.POINT]
        self.user32.WindowFromPoint.restype = wintypes.HWND
        self.user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self.user32.GetAncestor.restype = wintypes.HWND
        under = self.user32.WindowFromPoint(pt)
        if not under:
            return False
        root = self.user32.GetAncestor(under, 2)  # GA_ROOT
        return int(root or under) == int(hwnd)

    def cancel_composition(self) -> None:
        """丢弃正在输入的组字串 (如点击移动光标时), 与常见编辑器行为一致。

        点击落在输入法候选框上 (鼠标选字) 时不取消, 交给输入法正常上屏。
        """
        hwnd = self._get_foreground_window()
        if not hwnd:
            return
        himc = self.imm32.ImmGetContext(hwnd)
        if not himc:
            return
        try:
            self.imm32.ImmNotifyIME(himc, NI_COMPOSITIONSTR, CPS_CANCEL, 0)
        finally:
            self.imm32.ImmReleaseContext(hwnd, himc)
        self._composition_active = False
        self.composition_string = ""

    def refresh_input_method(self):
        """刷新输入法状态"""
        if not self._initialized:
            return

        # 先禁用再启用
        self.disable_ime()
        time.sleep(0.05)
        self.enable_ime()

    def set_commit_callback(self, callback: Optional[Callable[[str], None]]):
        """设置输入回调函数(可选)

        Args:
            callback: 回调函数,接收一个字符串参数(输入的文本)
                     如果不需要回调,只使用 get_result_string() 获取,可以不设置
        """
        self.commit_callback = callback

    def install_message_hook(self) -> bool:
        """安装消息钩子(内部自动调用,通常不需要手动调用)

        Returns:
            是否成功安装
        """
        if self._hook_handle:
            return True  # 已经安装

        # 创建回调函数(保持引用)
        self._hook_callback = HOOKPROC(self._message_hook_proc)

        # 获取当前线程 ID
        kernel32 = windll.kernel32
        thread_id = kernel32.GetCurrentThreadId()

        old_argtypes = self.user32.SetWindowsHookExW.argtypes
        argtypes = [
            c_int,
            HOOKPROC,
            wintypes.HINSTANCE,
            wintypes.DWORD,
        ]
        self.user32.SetWindowsHookExW.argtypes = argtypes

        # 安装 GetMessage 钩子
        self._hook_handle = self.user32.SetWindowsHookExW(
            WH_GETMESSAGE,
            self._hook_callback,
            None,  # hMod
            thread_id,
        )

        # 同时安装 CallWndProc 钩子(捕获更多消息)
        self._callwndproc_hook_callback = HOOKPROC(self._callwndproc_hook_proc)
        self._callwndproc_hook_handle = self.user32.SetWindowsHookExW(
            WH_CALLWNDPROC,
            self._callwndproc_hook_callback,
            None,
            thread_id,
        )

        self.user32.SetWindowsHookExW.argtypes = old_argtypes

        return self._hook_handle is not None

    def uninstall_message_hook(self) -> bool:
        """卸载消息钩子

        Returns:
            是否成功卸载
        """
        result1 = True
        result2 = True

        if self._hook_handle:
            result1 = self.user32.UnhookWindowsHookEx(self._hook_handle)
            self._hook_handle = None
            self._hook_callback = None

        if self._callwndproc_hook_handle:
            result2 = self.user32.UnhookWindowsHookEx(self._callwndproc_hook_handle)
            self._callwndproc_hook_handle = None
            self._callwndproc_hook_callback = None

        return bool(result1 and result2)

    def reset_result_tracking(self):
        """重置结果追踪状态(已废弃,仅为兼容性保留)"""
        pass

    def cleanup(self):
        """清理资源"""
        # 卸载钩子
        self.uninstall_message_hook()
        self._destroy_caret()

        self._initialized = False
        self._input_queue.clear()
        self.composition_callback = None
        self.commit_callback = None

    def __del__(self):
        """析构函数"""
        self.cleanup()
