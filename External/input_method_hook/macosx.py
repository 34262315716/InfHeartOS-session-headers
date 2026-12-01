"""
macOS IME 接入 (纯 Python ctypes 实现 NSTextInputClient).

核心思路:
- 在 Python 进程中, 通过 ObjC runtime 动态创建一个 NSView 子类 `BAIIMEView`,
  实现 NSTextInputClient 协议的全部方法。
- 当 ImGui 需要文本输入时, 把这个 NSView 作为 Blender 主 NSWindow contentView
  的子视图加入, 并 makeFirstResponder, 系统级 IME (拼音/Live Conversion) 直接命中。
- IME 合成的 marked text 与确认的 result text 经协议方法回调到 Python, 缓存为
  composition_string / result_queue, 由上层 ImGui 端按帧消费。
- keyDown: 中根据"是否被 IME 消化"决定: 已消化 -> 截流; 未消化 (方向/Esc/Enter)
  -> 通过 objc_msgSendSuper 沿 responder chain 回退到 Blender 的视图,
  让 Blender 的 wm 与 modal operator 继续看到这个键事件。

只支持 Apple Silicon (arm64), 与本插件 wheel 分发策略一致。

设计要点:
- 类注册一次, 实例可多个, 每实例状态保存在 Python 端 STATE 字典 (键: 实例指针),
  避免 ivar 内存布局相关复杂度。
- 所有 CFUNCTYPE 回调由全局 _IMP_REFS 与 STATE 共同强引用, 防止 GC 回收后
  ObjC 端再次调用导致段错误。
- NSWindow 通过 [NSApp keyWindow] / [NSApp mainWindow] 定位, 不再读 wmWindow
  内部偏移, 跨 Blender 版本稳定。
"""
from __future__ import annotations

import sys
import platform
import traceback
from collections import deque
from ctypes import POINTER, c_bool, c_double, c_uint64, c_void_p, CFUNCTYPE
from typing import Callable, Optional

from .ime import IMEManager

if sys.platform != "darwin":
    raise ImportError("macosx.py 仅在 macOS 下可导入")

if platform.machine().lower() != "arm64":
    raise ImportError("macosx.py 当前仅支持 Apple Silicon (arm64)")

from ._objc_bridge import (
    CGPoint,
    CGRect,
    CGSize,
    NSRange,
    NSRect,
    TE,
    add_method,
    add_protocol,
    add_struct_returning_method,
    alloc_class,
    cls,
    libobjc,
    msg,
    msg_super,
    nsstring_to_py,
    ns_array_with_object,
    register_class,
    sel,
    class_is_registered,
)


_NSNotFound = c_uint64(0xFFFFFFFFFFFFFFFF).value
_CLASS_NAME = "BAIIMEView"
STATE: dict[int, dict] = {}
_IMP_REFS: list = []


_sel_alloc = sel("alloc")
_sel_init = sel("init")
_sel_release = sel("release")
_sel_window = sel("window")
_sel_contentView = sel("contentView")
_sel_addSubview = sel("addSubview:")
_sel_removeFromSuperview = sel("removeFromSuperview")
_sel_makeFirstResponder = sel("makeFirstResponder:")
_sel_firstResponder = sel("firstResponder")
_sel_setFrame = sel("setFrame:")
_sel_setAlphaValue = sel("setAlphaValue:")
_sel_setHidden = sel("setHidden:")
_sel_superview = sel("superview")
_sel_bounds = sel("bounds")
_sel_keyWindow = sel("keyWindow")
_sel_mainWindow = sel("mainWindow")
_sel_sharedApplication = sel("sharedApplication")
_sel_interpretKeyEvents = sel("interpretKeyEvents:")
_sel_convertRectToScreen = sel("convertRectToScreen:")
_sel_array = sel("array")
_sel_backingScaleFactor = sel("backingScaleFactor")


def _ns_app() -> int:
    return msg(cls("NSApplication"), _sel_sharedApplication, c_void_p)


def _get_blender_window() -> int:
    """优先 keyWindow, 失败回落到 mainWindow; 都没有返回 0。"""
    app = _ns_app()
    if not app:
        return 0
    w = msg(app, _sel_keyWindow, c_void_p) or 0
    if not w:
        w = msg(app, _sel_mainWindow, c_void_p) or 0
    return w


def _empty_nsarray() -> int:
    return msg(cls("NSArray"), _sel_array, c_void_p)


def _imp_acceptsFirstResponder(self_id, _cmd) -> bool:
    return True


def _imp_hasMarkedText(self_id, _cmd) -> bool:
    s = STATE.get(self_id)
    return bool(s and s.get("marked_text"))


def _imp_markedRange(self_id, _cmd) -> NSRange:
    s = STATE.get(self_id)
    if s and s.get("marked_text"):
        return NSRange(location=0, length=len(s["marked_text"]))
    return NSRange(location=_NSNotFound, length=0)


def _imp_selectedRange(self_id, _cmd) -> NSRange:
    s = STATE.get(self_id)
    if s and s.get("marked_text"):
        return NSRange(location=0, length=len(s["marked_text"]))
    return NSRange(location=_NSNotFound, length=0)


def _imp_setMarkedText(self_id, _cmd, string_id, sel_range: NSRange, repl_range: NSRange) -> None:
    s = STATE.get(self_id)
    if s is None:
        return
    text = nsstring_to_py(string_id) if string_id else ""
    s["marked_text"] = text
    s["ime_consumed_this_event"] = True
    cb = s.get("composition_callback")
    if cb:
        try:
            cb(text)
        except Exception:
            traceback.print_exc()


def _imp_unmarkText(self_id, _cmd) -> None:
    s = STATE.get(self_id)
    if s is not None:
        s["marked_text"] = ""


def _imp_validAttributesForMarkedText(self_id, _cmd) -> int:
    return _empty_nsarray()


def _imp_attributedSubstringForProposedRange(self_id, _cmd, range_, actualRange_ptr) -> int:
    return 0


def _imp_insertText(self_id, _cmd, string_id, repl_range: NSRange) -> None:
    s = STATE.get(self_id)
    if s is None:
        return
    text = nsstring_to_py(string_id) if string_id else ""
    if text:
        s["result_queue"].append(text)
    s["marked_text"] = ""
    s["ime_consumed_this_event"] = True
    cb = s.get("commit_callback")
    if cb:
        try:
            cb(text)
        except Exception:
            traceback.print_exc()


def _imp_characterIndexForPoint(self_id, _cmd, point: CGPoint) -> int:
    return _NSNotFound


def _imp_firstRectForCharacterRange(self_id, _cmd, range_: NSRange, actualRange_ptr) -> NSRect:
    """返回候选窗的目标矩形 (屏幕坐标, Cocoa bottom-left 原点)。"""
    s = STATE.get(self_id)
    fallback = NSRect(origin=CGPoint(x=0, y=0), size=CGSize(width=1, height=1))
    if s is None:
        return fallback
    win = msg(self_id, _sel_window, c_void_p) or 0
    if not win:
        return s.get("composition_screen_rect", fallback)
    win_rect = s.get("composition_window_rect")
    if win_rect is None:
        return fallback
    return msg(win, _sel_convertRectToScreen, NSRect, (NSRect,), win_rect)


def _imp_doCommandBySelector(self_id, _cmd, selector) -> None:
    s = STATE.get(self_id)
    if s is None:
        return
    if s.get("marked_text"):
        s["ime_consumed_this_event"] = True


def _imp_hitTest(self_id, _cmd, point: CGPoint) -> int:
    """返回 nil; 我们这个 view 永远不该截鼠标, 所有点击都让给 superview。

    没这个的话, 当 set_composition_imgui_position 把 view 移到光标处, 用户点击
    那 1pt 就会被我们消化, 而不是被 ImGui / Blender 看到。
    """
    return 0


def _imp_keyDown(self_id, _cmd, event_id) -> None:
    """先调 interpretKeyEvents 让 IME 有机会处理; IME 没消化的键沿 responder chain 回退给 Blender。"""
    s = STATE.get(self_id)
    if s is None:
        return
    s["ime_consumed_this_event"] = False
    composing_before = bool(s.get("marked_text"))
    arr = ns_array_with_object(event_id)
    if arr:
        msg(self_id, _sel_interpretKeyEvents, None, (c_void_p,), arr)
    composing_after = bool(s.get("marked_text"))
    if s["ime_consumed_this_event"] or composing_before or composing_after:
        return
    super_class = libobjc.class_getSuperclass(libobjc.object_getClass(self_id))
    if super_class:
        msg_super(self_id, super_class, sel("keyDown:"), None, (c_void_p,), event_id)


_IMP_acceptsFirstResponder = CFUNCTYPE(c_bool, c_void_p, c_void_p)(_imp_acceptsFirstResponder)
_IMP_hasMarkedText = CFUNCTYPE(c_bool, c_void_p, c_void_p)(_imp_hasMarkedText)
_IMP_setMarkedText = CFUNCTYPE(None, c_void_p, c_void_p, c_void_p, NSRange, NSRange)(_imp_setMarkedText)
_IMP_unmarkText = CFUNCTYPE(None, c_void_p, c_void_p)(_imp_unmarkText)
_IMP_validAttributesForMarkedText = CFUNCTYPE(c_void_p, c_void_p, c_void_p)(_imp_validAttributesForMarkedText)
_IMP_attributedSubstringForProposedRange = CFUNCTYPE(c_void_p, c_void_p, c_void_p, NSRange, POINTER(NSRange))(_imp_attributedSubstringForProposedRange)
_IMP_insertText = CFUNCTYPE(None, c_void_p, c_void_p, c_void_p, NSRange)(_imp_insertText)
_IMP_characterIndexForPoint = CFUNCTYPE(c_uint64, c_void_p, c_void_p, CGPoint)(_imp_characterIndexForPoint)
_IMP_doCommandBySelector = CFUNCTYPE(None, c_void_p, c_void_p, c_void_p)(_imp_doCommandBySelector)
_IMP_keyDown = CFUNCTYPE(None, c_void_p, c_void_p, c_void_p)(_imp_keyDown)
_IMP_hitTest = CFUNCTYPE(c_void_p, c_void_p, c_void_p, CGPoint)(_imp_hitTest)

_IMP_REFS.extend([
    _IMP_acceptsFirstResponder,
    _IMP_hasMarkedText,
    _IMP_setMarkedText,
    _IMP_unmarkText,
    _IMP_validAttributesForMarkedText,
    _IMP_attributedSubstringForProposedRange,
    _IMP_insertText,
    _IMP_characterIndexForPoint,
    _IMP_doCommandBySelector,
    _IMP_keyDown,
    _IMP_hitTest,
])


def _ensure_class_registered() -> int:
    """注册 BAIIMEView 一次; 多次 enable/reload 复用同一个类。

    其中 markedRange / selectedRange / firstRectForCharacterRange:actualRange:
    返回 struct, ctypes CFUNCTYPE 不允许 struct restype, 所以走 libffi 闭包
    (add_struct_returning_method)。其它方法仍用普通 CFUNCTYPE。
    """
    if class_is_registered(_CLASS_NAME):
        return cls(_CLASS_NAME)

    klass = alloc_class("NSView", _CLASS_NAME)

    enc_struct_NSRange = TE.NSRange
    enc_struct_NSRect = TE.CGRect

    add_method(klass, "acceptsFirstResponder", _IMP_acceptsFirstResponder, TE.BOOL + TE.SELF + TE.CMD)
    add_method(klass, "hasMarkedText", _IMP_hasMarkedText, TE.BOOL + TE.SELF + TE.CMD)

    add_struct_returning_method(
        klass,
        "markedRange",
        NSRange,
        (c_void_p, c_void_p),
        enc_struct_NSRange + TE.SELF + TE.CMD,
        _imp_markedRange,
    )
    add_struct_returning_method(
        klass,
        "selectedRange",
        NSRange,
        (c_void_p, c_void_p),
        enc_struct_NSRange + TE.SELF + TE.CMD,
        _imp_selectedRange,
    )

    add_method(
        klass,
        "setMarkedText:selectedRange:replacementRange:",
        _IMP_setMarkedText,
        TE.VOID + TE.SELF + TE.CMD + TE.ID + enc_struct_NSRange + enc_struct_NSRange,
    )
    add_method(klass, "unmarkText", _IMP_unmarkText, TE.VOID + TE.SELF + TE.CMD)
    add_method(klass, "validAttributesForMarkedText", _IMP_validAttributesForMarkedText, TE.ID + TE.SELF + TE.CMD)
    add_method(
        klass,
        "attributedSubstringForProposedRange:actualRange:",
        _IMP_attributedSubstringForProposedRange,
        TE.ID + TE.SELF + TE.CMD + enc_struct_NSRange + TE.NSRangePtr,
    )
    add_method(
        klass,
        "insertText:replacementRange:",
        _IMP_insertText,
        TE.VOID + TE.SELF + TE.CMD + TE.ID + enc_struct_NSRange,
    )
    add_method(
        klass,
        "characterIndexForPoint:",
        _IMP_characterIndexForPoint,
        TE.UINT64 + TE.SELF + TE.CMD + TE.CGPoint,
    )

    add_struct_returning_method(
        klass,
        "firstRectForCharacterRange:actualRange:",
        NSRect,
        (c_void_p, c_void_p, NSRange, c_void_p),
        enc_struct_NSRect + TE.SELF + TE.CMD + enc_struct_NSRange + TE.NSRangePtr,
        _imp_firstRectForCharacterRange,
    )

    add_method(klass, "doCommandBySelector:", _IMP_doCommandBySelector, TE.VOID + TE.SELF + TE.CMD + TE.SEL_T)
    add_method(klass, "keyDown:", _IMP_keyDown, TE.VOID + TE.SELF + TE.CMD + TE.ID)
    add_method(klass, "hitTest:", _IMP_hitTest, TE.ID + TE.SELF + TE.CMD + TE.CGPoint)

    try:
        add_protocol(klass, "NSTextInputClient")
    except Exception:
        pass

    register_class(klass)
    return klass


class MacOSIMEManager(IMEManager):
    """基于纯 ctypes ObjC 子类化的 macOS IME 管理器。"""

    def __init__(self):
        super().__init__()

        klass = _ensure_class_registered()

        view = msg(klass, _sel_alloc, c_void_p)
        view = msg(view, _sel_init, c_void_p)
        if not view:
            raise RuntimeError("BAIIMEView 实例化失败")

        STATE[view] = {
            "marked_text": "",
            "result_queue": deque(maxlen=256),
            "ime_consumed_this_event": False,
            "composition_window_rect": None,
            "composition_screen_rect": None,
            "commit_callback": None,
            "composition_callback": None,
        }
        self._view: int = view
        self._window: int = 0
        self._is_enabled: bool = False

        # 不能 setHidden:YES, hidden view 在 isHiddenOrHasHiddenAncestor=YES 时
        # 不被允许成为 firstResponder; 这是 reattach 时的隐性失败源。
        # 改用 alphaValue=0 让其不可见但仍可接受焦点。view 默认 frame=(0,0,0,0)
        # 也已经看不见, 这里留作双保险。
        msg(view, _sel_setAlphaValue, None, (c_double,), 0.0)

    def _state(self) -> dict:
        s = STATE.get(self._view)
        if s is None:
            raise RuntimeError("BAIIMEView 状态丢失")
        return s

    def _attach_to_window(self, window: int) -> bool:
        """把视图加进 contentView (若尚未加入), 并 makeFirstResponder。"""
        if not window:
            return False
        content_view = msg(window, _sel_contentView, c_void_p)
        if not content_view:
            return False
        cur_super = msg(self._view, _sel_superview, c_void_p) or 0
        if cur_super != content_view:
            if cur_super:
                msg(self._view, _sel_removeFromSuperview, None)
            msg(content_view, _sel_addSubview, None, (c_void_p,), self._view)
        ok = msg(window, _sel_makeFirstResponder, c_bool, (c_void_p,), self._view)
        if ok:
            self._window = window
        return bool(ok)

    def enable_ime(self) -> bool:
        """幂等: 即使已经 _is_enabled, 只要没拿到 firstResponder 也会重新争。

        点击 ImGui 区域时 Blender contentView 会在 mouseDown: 里抢 firstResponder,
        不在 enable_ime 里反复争是 reclaim 不回来的根因之一。 真正的"每帧守护"由
        refresh_input_method 负责, 这里把幂等性补上, 保证两条路径都能恢复。
        """
        try:
            window = _get_blender_window()
            if not window:
                return False
            if not self._attach_to_window(window):
                return False
            self._is_enabled = True
            return True
        except Exception:
            traceback.print_exc()
            return False

    def disable_ime(self) -> bool:
        if not self._is_enabled:
            return True
        try:
            if self._window:
                cur_first = msg(self._window, _sel_firstResponder, c_void_p) or 0
                if cur_first == self._view:
                    content_view = msg(self._window, _sel_contentView, c_void_p) or 0
                    msg(
                        self._window,
                        _sel_makeFirstResponder,
                        c_bool,
                        (c_void_p,),
                        content_view,
                    )
            s = self._state()
            s["marked_text"] = ""
            s["ime_consumed_this_event"] = False
            self._is_enabled = False
            return True
        except Exception:
            traceback.print_exc()
            return False

    def is_composing(self) -> bool:
        if not self._is_enabled:
            return False
        return bool(self._state().get("marked_text"))

    def cancel_composition(self) -> None:
        try:
            self._state()["marked_text"] = ""
        except Exception:
            pass

    def get_composition_string(self) -> str:
        return self._state().get("marked_text", "")

    def get_result_string(self) -> str:
        q: deque = self._state()["result_queue"]
        if not q:
            return ""
        return q.popleft()

    def set_commit_callback(self, callback: Optional[Callable]):
        self.commit_callback = callback
        self._state()["commit_callback"] = callback

    def set_composition_callback(self, callback: Optional[Callable]):
        self.composition_callback = callback
        self._state()["composition_callback"] = callback

    def set_composition_position(self, x: int, y: int, line_height: int = 24) -> None:
        """通用接口: x, y 视为 NSWindow contentView 局部"窗口左上原点"语义的点坐标。

        内部翻 Y 后写到 view.frame, 候选窗口由系统据此放置。如果调用方持有的是
        ImGui 像素坐标, 应优先用 set_composition_imgui_position, 不要走这里。
        """
        if not self._view:
            return
        try:
            x = float(x)
            y = float(y)
            line_height_f = max(float(line_height), 4.0)

            window = self._window or _get_blender_window()
            if not window:
                return
            content_view = msg(window, _sel_contentView, c_void_p) or 0
            if not content_view:
                return

            bounds: CGRect = msg(content_view, _sel_bounds, CGRect)
            cocoa_y = float(bounds.size.height) - y - line_height_f

            frame = CGRect(
                origin=CGPoint(x=x, y=cocoa_y),
                size=CGSize(width=1.0, height=line_height_f),
            )
            msg(self._view, _sel_setFrame, None, (CGRect,), frame)
            self._state()["composition_window_rect"] = frame
        except Exception:
            traceback.print_exc()

    def _set_composition_imgui_position_impl(
        self,
        imgui_x: float,
        imgui_y: float,
        line_height: float,
        region_x: int,
        region_y: int,
        region_height: int,
    ) -> None:
        """把 ImGui 给到的输入光标坐标 (region 像素, 左上原点) 翻成 NSWindow
        contentView 点坐标 (Cocoa, 左下原点) 并写到 view.frame。

        region_x / region_y 是 Blender 当前 region 在 NSWindow 像素坐标系下
        的左下角偏移 (bpy.context.region.x / .y), region_height 是 region 像素高。
        backing_scale_factor 通过 NSWindow 直接读, 不依赖外部信息。
        """
        if not self._view:
            return
        try:
            window = self._window or _get_blender_window()
            if not window:
                return

            backing = msg(window, _sel_backingScaleFactor, c_double) or 1.0
            if backing <= 0:
                backing = 1.0

            line_h_px = max(float(line_height), 8.0)
            y_in_region_bottom_px = float(region_height) - float(imgui_y) - line_h_px

            x_window_px = float(region_x) + float(imgui_x)
            y_window_px = float(region_y) + y_in_region_bottom_px

            x_pts = x_window_px / backing
            y_pts = y_window_px / backing
            line_h_pts = line_h_px / backing

            frame = CGRect(
                origin=CGPoint(x=x_pts, y=y_pts),
                size=CGSize(width=1.0, height=line_h_pts),
            )
            msg(self._view, _sel_setFrame, None, (CGRect,), frame)
            self._state()["composition_window_rect"] = frame
        except Exception:
            traceback.print_exc()

    def tick_steady_state(self) -> None:
        """每帧从 app.refresh_ime_status 调用, 把 IME view 维持在"firstResponder
        且挂在当前 keyWindow contentView 下"的稳态。

        三种打破稳态的真实路径都在这里收敛:
        1. 用户点击 ImGui 区域 → BlenderWindowView.mouseDown: 抢 firstResponder
        2. 用户切换 Blender 多个 NSWindow → keyWindow 变了, 旧 _window 失效
        3. Blender 自身 reload / area 重建 → contentView 被替换

        命中稳态时只会做 4 次 ObjC msg (查 keyWindow / contentView / superview /
        firstResponder), 实际 reattach 才会写状态, 整体微秒级开销, 可以每帧调。
        """
        if not self._is_enabled:
            return
        try:
            window = _get_blender_window()
            if not window:
                return
            content_view = msg(window, _sel_contentView, c_void_p) or 0
            if not content_view:
                return

            cur_super = msg(self._view, _sel_superview, c_void_p) or 0
            if cur_super != content_view:
                if cur_super:
                    msg(self._view, _sel_removeFromSuperview, None)
                msg(content_view, _sel_addSubview, None, (c_void_p,), self._view)
                self._window = window

            cur_first = msg(window, _sel_firstResponder, c_void_p) or 0
            if cur_first != self._view:
                msg(
                    window,
                    _sel_makeFirstResponder,
                    c_bool,
                    (c_void_p,),
                    self._view,
                )
                self._window = window
        except Exception:
            traceback.print_exc()

    def cleanup(self) -> None:
        try:
            self.disable_ime()
            if self._view:
                cur_super = msg(self._view, _sel_superview, c_void_p) or 0
                if cur_super:
                    msg(self._view, _sel_removeFromSuperview, None)
                STATE.pop(self._view, None)
                msg(self._view, _sel_release, None)
                self._view = 0
            self._window = 0
            self._is_enabled = False
        except Exception:
            traceback.print_exc()

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass
