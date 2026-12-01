"""
纯 ctypes 的 Objective-C runtime 桥接, 仅支持 macOS arm64.

提供:
- 基础 struct: NSRange / CGPoint / CGSize / CGRect (NSPoint/NSSize/NSRect 别名)
- runtime 句柄: cls / sel / protocol
- 类型化 objc_msgSend / objc_msgSendSuper 调用 (按签名缓存 CFUNCTYPE)
- 动态类创建: alloc_class / add_method / add_protocol / register
- NSString 与 Python str 互转
- 类型编码字典 (TE), 已覆盖 NSTextInputClient 协议所有方法

约束 (仅 arm64):
- 所有 struct 返回 / 入参均通过寄存器 / x8 indirect 走标准 AAPCS64, libffi 自动处理
- 不需要区分 objc_msgSend / objc_msgSend_stret (后者仅 x86)

实现注意:
- 创建的 IMP 回调对象必须由 Python 端持有引用, 否则 GC 后被 ObjC 调用会段错误
- selector 全部经 sel_registerName, 一次注册多次复用
"""
from __future__ import annotations

import ctypes
import ctypes.util
import platform
import sys
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_bool,
    c_char_p,
    c_double,
    c_size_t,
    c_uint,
    c_uint8,
    c_uint16,
    c_uint64,
    c_void_p,
    pointer,
    sizeof,
)
from typing import Any, Callable

if sys.platform != "darwin":
    raise RuntimeError("_objc_bridge 仅在 macOS 下可用")

if platform.machine().lower() != "arm64":
    raise RuntimeError("_objc_bridge 当前仅支持 Apple Silicon (arm64)")


_libobjc_path = ctypes.util.find_library("objc")
if _libobjc_path is None:
    raise RuntimeError("无法定位 libobjc")

libobjc = ctypes.CDLL(_libobjc_path)

_appkit_path = ctypes.util.find_library("AppKit")
if _appkit_path is not None:
    ctypes.CDLL(_appkit_path)

_foundation_path = ctypes.util.find_library("Foundation")
if _foundation_path is not None:
    ctypes.CDLL(_foundation_path)


class NSRange(Structure):
    _fields_ = [("location", c_uint64), ("length", c_uint64)]


class CGPoint(Structure):
    _fields_ = [("x", c_double), ("y", c_double)]


class CGSize(Structure):
    _fields_ = [("width", c_double), ("height", c_double)]


class CGRect(Structure):
    _fields_ = [("origin", CGPoint), ("size", CGSize)]


NSPoint = CGPoint
NSSize = CGSize
NSRect = CGRect


class objc_super(Structure):
    _fields_ = [("receiver", c_void_p), ("super_class", c_void_p)]


libobjc.objc_getClass.argtypes = [c_char_p]
libobjc.objc_getClass.restype = c_void_p

libobjc.objc_getMetaClass.argtypes = [c_char_p]
libobjc.objc_getMetaClass.restype = c_void_p

libobjc.objc_getProtocol.argtypes = [c_char_p]
libobjc.objc_getProtocol.restype = c_void_p

libobjc.sel_registerName.argtypes = [c_char_p]
libobjc.sel_registerName.restype = c_void_p

libobjc.objc_allocateClassPair.argtypes = [c_void_p, c_char_p, c_size_t]
libobjc.objc_allocateClassPair.restype = c_void_p

libobjc.class_addMethod.argtypes = [c_void_p, c_void_p, c_void_p, c_char_p]
libobjc.class_addMethod.restype = c_bool

libobjc.class_addProtocol.argtypes = [c_void_p, c_void_p]
libobjc.class_addProtocol.restype = c_bool

libobjc.class_addIvar.argtypes = [c_void_p, c_char_p, c_size_t, c_uint8, c_char_p]
libobjc.class_addIvar.restype = c_bool

libobjc.objc_registerClassPair.argtypes = [c_void_p]
libobjc.objc_registerClassPair.restype = None

libobjc.class_getSuperclass.argtypes = [c_void_p]
libobjc.class_getSuperclass.restype = c_void_p

libobjc.object_getClass.argtypes = [c_void_p]
libobjc.object_getClass.restype = c_void_p


def cls(name: str) -> int:
    p = libobjc.objc_getClass(name.encode())
    if not p:
        raise RuntimeError(f"未找到 ObjC 类: {name}")
    return p


def sel(name: str) -> int:
    return libobjc.sel_registerName(name.encode())


def protocol(name: str) -> int:
    p = libobjc.objc_getProtocol(name.encode())
    if not p:
        raise RuntimeError(f"未找到 ObjC 协议: {name}")
    return p


_send_cache: dict[tuple, Any] = {}


def _make_send(restype: Any, argtypes: tuple) -> Any:
    """按签名缓存 CFUNCTYPE 化的 objc_msgSend, 复用减少开销。"""
    key = (restype, tuple(argtypes))
    fn = _send_cache.get(key)
    if fn is None:
        full = (c_void_p, c_void_p) + tuple(argtypes)
        fn = CFUNCTYPE(restype, *full)(("objc_msgSend", libobjc))
        _send_cache[key] = fn
    return fn


def msg(target: int, selector: int, restype: Any = c_void_p, argtypes: tuple = (), *args) -> Any:
    """objc_msgSend(target, selector, ...args) 显式签名版本。"""
    if not target:
        return None
    fn = _make_send(restype, argtypes)
    return fn(target, selector, *args)


_send_super_cache: dict[tuple, Any] = {}


def _make_send_super(restype: Any, argtypes: tuple) -> Any:
    key = (restype, tuple(argtypes))
    fn = _send_super_cache.get(key)
    if fn is None:
        full = (POINTER(objc_super), c_void_p) + tuple(argtypes)
        fn = CFUNCTYPE(restype, *full)(("objc_msgSendSuper", libobjc))
        _send_super_cache[key] = fn
    return fn


def msg_super(receiver: int, super_class: int, selector: int, restype: Any = c_void_p, argtypes: tuple = (), *args) -> Any:
    """objc_msgSendSuper: 调用父类实现, 用于 keyDown: 沿 responder chain 转发。"""
    if not receiver:
        return None
    sup = objc_super(receiver=receiver, super_class=super_class)
    fn = _make_send_super(restype, argtypes)
    return fn(byref(sup), selector, *args)


_NSString_cls = cls("NSString")
_NSArray_cls = cls("NSArray")
_NSAttributedString_cls = cls("NSAttributedString")

_sel_stringWithUTF8String = sel("stringWithUTF8String:")
_sel_UTF8String = sel("UTF8String")
_sel_length = sel("length")
_sel_string = sel("string")
_sel_arrayWithObject = sel("arrayWithObject:")
_sel_alloc = sel("alloc")
_sel_init = sel("init")
_sel_initWithString = sel("initWithString:")
_sel_release = sel("release")
_sel_autorelease = sel("autorelease")
_sel_respondsToSelector = sel("respondsToSelector:")


def responds_to(obj: int, selector: int) -> bool:
    if not obj:
        return False
    return bool(msg(obj, _sel_respondsToSelector, c_bool, (c_void_p,), selector))


def py_to_nsstring(s: str) -> int:
    """Python str -> autoreleased NSString*; 返回 0 表示 None。"""
    if s is None:
        return 0
    encoded = s.encode("utf-8")
    return msg(_NSString_cls, _sel_stringWithUTF8String, c_void_p, (c_char_p,), encoded)


def nsstring_to_py(ns_str: int) -> str:
    """NSString* / NSAttributedString* -> Python str。

    用 respondsToSelector: 判别避免对 NSString 误调 -string (NSAttrString 才有),
    在 IME insertText / setMarkedText 回调里两种类型都会出现。
    """
    if not ns_str:
        return ""
    if responds_to(ns_str, _sel_UTF8String):
        cstr = msg(ns_str, _sel_UTF8String, c_char_p)
        if cstr:
            return cstr.decode("utf-8", errors="replace")
        return ""
    if responds_to(ns_str, _sel_string):
        inner = msg(ns_str, _sel_string, c_void_p)
        if inner and responds_to(inner, _sel_UTF8String):
            cstr = msg(inner, _sel_UTF8String, c_char_p)
            if cstr:
                return cstr.decode("utf-8", errors="replace")
    return ""


def ns_array_with_object(obj: int) -> int:
    return msg(_NSArray_cls, _sel_arrayWithObject, c_void_p, (c_void_p,), obj)


def alloc_class(super_cls_name: str, new_cls_name: str) -> int:
    """objc_allocateClassPair, 失败返回已有的同名类。"""
    super_cls = cls(super_cls_name)
    new_cls = libobjc.objc_allocateClassPair(super_cls, new_cls_name.encode(), 0)
    if not new_cls:
        existing = libobjc.objc_getClass(new_cls_name.encode())
        if existing:
            return existing
        raise RuntimeError(f"objc_allocateClassPair 失败: {new_cls_name}")
    return new_cls


_imp_refs: list[Any] = []


def add_method(klass: int, sel_name: str, cfunc: Any, type_encoding: bytes) -> None:
    """class_addMethod; cfunc 必须是 CFUNCTYPE 包装过的 Python 回调对象,
    必须挂在调用方自己的容器里以避免 GC, 这里也再保一份引用。"""
    sel_id = sel(sel_name)
    imp = ctypes.cast(cfunc, c_void_p)
    if not libobjc.class_addMethod(klass, sel_id, imp, type_encoding):
        raise RuntimeError(f"class_addMethod 失败: {sel_name}")
    _imp_refs.append(cfunc)


def add_protocol(klass: int, proto_name: str) -> bool:
    return bool(libobjc.class_addProtocol(klass, protocol(proto_name)))


def register_class(klass: int) -> None:
    libobjc.objc_registerClassPair(klass)


def class_is_registered(name: str) -> bool:
    return bool(libobjc.objc_getClass(name.encode()))


class TE:
    """Type Encoding 常量, 拼装方法签名时复用。
    参考: https://developer.apple.com/library/archive/documentation/Cocoa/Conceptual/ObjCRuntimeGuide/Articles/ocrtTypeEncodings.html
    """

    SELF = b"@"
    CMD = b":"
    VOID = b"v"
    ID = b"@"
    SEL_T = b":"
    BOOL = b"B"
    INT32 = b"i"
    UINT64 = b"Q"
    DOUBLE = b"d"
    PTR_VOID = b"^v"
    NSRange = b"{_NSRange=QQ}"
    NSRangePtr = b"^{_NSRange=QQ}"
    CGPoint = b"{CGPoint=dd}"
    CGSize = b"{CGSize=dd}"
    CGRect = b"{CGRect={CGPoint=dd}{CGSize=dd}}"

    @staticmethod
    def make(*parts: bytes) -> bytes:
        """sig(ret, [self/cmd], *args). 调用方需手动按顺序传入。"""
        return b"".join(parts)


# ============================================================================
# libffi 闭包: 仅用于 ctypes 不支持的 "回调返回 struct" 场景 (markedRange/
# selectedRange/firstRectForCharacterRange)。其它方法继续走 CFUNCTYPE。
#
# libffi.dylib 是 macOS 系统自带 (随 Python ctypes 一起被加载), 不引入新依赖。
# ARM64 ABI 由 libffi 内部完整覆盖, 无需手动处理寄存器分配。
# ============================================================================

_libffi_path = ctypes.util.find_library("ffi")
if _libffi_path is None:
    raise RuntimeError("libffi 未找到 (macOS 应当自带)")

libffi = ctypes.CDLL(_libffi_path)


class _FFIType(Structure):
    pass


_FFIType._fields_ = [
    ("size", c_size_t),
    ("alignment", c_uint16),
    ("type", c_uint16),
    ("elements", POINTER(POINTER(_FFIType))),
]


class _FFICif(Structure):
    """ffi_cif 不同 libffi 版本字段略有差异; 给一块够大的 buffer 让 libffi 自行填写。"""

    _fields_ = [("__opaque__", ctypes.c_byte * 256)]


_FFI_TYPE_VOID = 0
_FFI_TYPE_DOUBLE = 3
_FFI_TYPE_UINT64 = 11
_FFI_TYPE_STRUCT = 13
_FFI_TYPE_POINTER = 14
_FFI_OK = 0
_FFI_DEFAULT_ABI = 1

ffi_type_void = _FFIType.in_dll(libffi, "ffi_type_void")
ffi_type_pointer = _FFIType.in_dll(libffi, "ffi_type_pointer")
ffi_type_uint64 = _FFIType.in_dll(libffi, "ffi_type_uint64")
ffi_type_double = _FFIType.in_dll(libffi, "ffi_type_double")

libffi.ffi_prep_cif.argtypes = [
    POINTER(_FFICif),
    c_uint,
    c_uint,
    POINTER(_FFIType),
    POINTER(POINTER(_FFIType)),
]
libffi.ffi_prep_cif.restype = c_uint

libffi.ffi_closure_alloc.argtypes = [c_size_t, POINTER(c_void_p)]
libffi.ffi_closure_alloc.restype = c_void_p

libffi.ffi_closure_free.argtypes = [c_void_p]
libffi.ffi_closure_free.restype = None

_FFI_CLOSURE_FUN = CFUNCTYPE(None, POINTER(_FFICif), c_void_p, POINTER(c_void_p), c_void_p)

libffi.ffi_prep_closure_loc.argtypes = [
    c_void_p,
    POINTER(_FFICif),
    _FFI_CLOSURE_FUN,
    c_void_p,
    c_void_p,
]
libffi.ffi_prep_closure_loc.restype = c_uint


def _make_struct_ffi_type(field_ffi_types: list) -> tuple[_FFIType, Any]:
    """根据字段列表构造 FFI_TYPE_STRUCT, 返回 (ffi_type 实例, 持有引用的元组)。

    libffi 自己根据 elements 数组里的子 type 推 size/alignment, 我们留 0 即可。
    """
    n = len(field_ffi_types)
    elements_arr = (POINTER(_FFIType) * (n + 1))()
    for i, t in enumerate(field_ffi_types):
        elements_arr[i] = pointer(t)
    elements_arr[n] = POINTER(_FFIType)()
    t = _FFIType(size=0, alignment=0, type=_FFI_TYPE_STRUCT, elements=elements_arr)
    holder = (elements_arr, field_ffi_types)
    return t, holder


_NSRange_ffi, _NSRange_holder = _make_struct_ffi_type([ffi_type_uint64, ffi_type_uint64])
_CGPoint_ffi, _CGPoint_holder = _make_struct_ffi_type([ffi_type_double, ffi_type_double])
_CGSize_ffi, _CGSize_holder = _make_struct_ffi_type([ffi_type_double, ffi_type_double])
_CGRect_ffi, _CGRect_holder = _make_struct_ffi_type(
    [_CGPoint_ffi, _CGSize_ffi]
)


_PY_TO_FFI: dict[Any, _FFIType] = {
    None: ffi_type_void,
    c_void_p: ffi_type_pointer,
    c_uint64: ffi_type_uint64,
    c_double: ffi_type_double,
    NSRange: _NSRange_ffi,
    CGPoint: _CGPoint_ffi,
    CGSize: _CGSize_ffi,
    CGRect: _CGRect_ffi,
}


_CLOSURE_HOLD: list = []


def make_struct_returning_imp(
    restype: Any,
    argtypes: tuple,
    py_func: Callable,
) -> int:
    """造一个返回 struct 的 IMP 闭包, 返回值是可执行入口的 void* 地址。

    restype: ctypes 类型 (NSRange / CGRect 等); 不能用 None
    argtypes: tuple of ctypes 类型 (含前两个 self / SEL=c_void_p)
    py_func: 接受 (self_id, _cmd, ...rest) 返回 restype 实例的 Python 函数

    所有 libffi 资源 (ffi_cif / arg ptr 数组 / closure / cb) 由全局 _CLOSURE_HOLD
    强引用避免 GC, 类一旦注册其 IMP 应当与进程同寿。
    """
    if restype not in _PY_TO_FFI:
        raise ValueError(f"不支持的返回类型: {restype}")
    rtype_ffi = _PY_TO_FFI[restype]

    n = len(argtypes)
    atypes_arr = (POINTER(_FFIType) * n)()
    for i, T in enumerate(argtypes):
        ffi_t = _PY_TO_FFI.get(T)
        if ffi_t is None:
            raise ValueError(f"不支持的参数类型 #{i}: {T}")
        atypes_arr[i] = pointer(ffi_t)

    cif = _FFICif()
    rc = libffi.ffi_prep_cif(byref(cif), _FFI_DEFAULT_ABI, n, byref(rtype_ffi), atypes_arr)
    if rc != _FFI_OK:
        raise RuntimeError(f"ffi_prep_cif 失败: rc={rc}")

    code_p = c_void_p()
    closure = libffi.ffi_closure_alloc(sizeof(_FFICif) + 256, byref(code_p))
    if not closure:
        raise RuntimeError("ffi_closure_alloc 失败")

    def _trampoline(cif_ptr, ret_ptr, args_ptr, user_data):
        py_args = []
        for i, T in enumerate(argtypes):
            arg_addr = args_ptr[i]
            if T is c_void_p:
                v = c_void_p.from_address(arg_addr).value
                py_args.append(v if v is not None else 0)
            elif issubclass(T, Structure):
                py_args.append(T.from_address(arg_addr))
            else:
                py_args.append(T.from_address(arg_addr).value)
        try:
            result = py_func(*py_args)
        except Exception:
            import traceback as _tb

            _tb.print_exc()
            result = restype()
        if result is None:
            result = restype()
        ctypes.memmove(ret_ptr, byref(result), sizeof(restype))

    cb = _FFI_CLOSURE_FUN(_trampoline)
    rc = libffi.ffi_prep_closure_loc(closure, byref(cif), cb, None, code_p)
    if rc != _FFI_OK:
        raise RuntimeError(f"ffi_prep_closure_loc 失败: rc={rc}")

    _CLOSURE_HOLD.append((closure, cb, cif, atypes_arr, rtype_ffi))
    return code_p.value


def add_struct_returning_method(
    klass: int,
    sel_name: str,
    restype: Any,
    argtypes: tuple,
    type_encoding: bytes,
    py_func: Callable,
) -> None:
    """class_addMethod 包装, 专用于返回 struct 的方法 (走 libffi 闭包)。"""
    imp_addr = make_struct_returning_imp(restype, argtypes, py_func)
    sel_id = sel(sel_name)
    if not libobjc.class_addMethod(klass, sel_id, c_void_p(imp_addr), type_encoding):
        raise RuntimeError(f"class_addMethod (struct ret) 失败: {sel_name}")
