from __future__ import annotations

import bpy

from ...i18n import PROP_TCTX

PROP_PATH = "window_manager.bas_color_picker_scratch.color"

_active_popup_id: str | None = None
_saw_eyedropper = False
_wait_mouse_release = False
_pending_rgb: tuple[float, float, float] | None = None
_pending_context: bpy.types.Context | None = None


class BAS_ColorPickerScratch(bpy.types.PropertyGroup):
    color: bpy.props.FloatVectorProperty(
        name="Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(1.0, 1.0, 1.0),
        translation_context=PROP_TCTX,
    )


def _get_scratch() -> BAS_ColorPickerScratch:
    return bpy.context.window_manager.bas_color_picker_scratch


def is_eyedropper_modal_running(win: bpy.types.Window | None = None) -> bool:
    if win is None:
        win = bpy.context.window
    if win is None:
        return False
    try:
        for mo in win.modal_operators:
            bid = getattr(mo, "bl_idname", "") or ""
            if bid == "UI_OT_eyedropper_color" or bid.endswith("eyedropper_color"):
                return True
    except Exception:
        pass
    return False


def is_eyedropper_active(popup_id: str) -> bool:
    if _active_popup_id != popup_id:
        return False
    return _wait_mouse_release or is_eyedropper_modal_running()


def clear_eyedropper_session() -> None:
    global _active_popup_id, _saw_eyedropper, _wait_mouse_release, _pending_rgb, _pending_context
    _active_popup_id = None
    _saw_eyedropper = False
    _wait_mouse_release = False
    _pending_rgb = None
    _pending_context = None


def _invoke_native_eyedropper(
    rgb: tuple[float, ...],
    context: bpy.types.Context | None,
) -> bool:
    """在鼠标已松开后启动 Blender 原生吸管（点击确认 / 拖动连续采样）。"""
    global _saw_eyedropper

    ctx = context or bpy.context
    wm = ctx.window_manager
    scratch = wm.bas_color_picker_scratch
    scratch.color = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    _saw_eyedropper = False

    try:
        with ctx.temp_override(window=ctx.window, area=ctx.area):
            ret = bpy.ops.ui.eyedropper_color("INVOKE_DEFAULT", prop_data_path=PROP_PATH)
    except Exception:
        clear_eyedropper_session()
        return False

    if ret != {"RUNNING_MODAL"}:
        clear_eyedropper_session()
        return False
    return True


def arm_eyedropper(*, popup_id: str, rgb: tuple[float, ...], context: bpy.types.Context | None = None) -> bool:
    """进入拾色状态；待按钮点击释放后再启动原生吸管，避免同一次点击立刻采样。"""
    global _active_popup_id, _wait_mouse_release, _pending_rgb, _pending_context

    if is_eyedropper_modal_running(context.window if context else bpy.context.window):
        return False

    if _active_popup_id == popup_id and _wait_mouse_release:
        clear_eyedropper_session()
        return False

    _active_popup_id = popup_id
    _pending_rgb = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    _pending_context = context
    _wait_mouse_release = True
    return True


def tick_eyedropper_release(mouse_down: bool) -> None:
    """每帧调用：鼠标松开后启动原生吸管。"""
    global _wait_mouse_release

    if not _wait_mouse_release or _pending_rgb is None:
        return
    if mouse_down:
        return

    _wait_mouse_release = False
    _invoke_native_eyedropper(_pending_rgb, _pending_context)


def invoke_eyedropper(*, popup_id: str, rgb: tuple[float, ...], context: bpy.types.Context | None = None) -> bool:
    """兼容旧调用：改为先 arm，再由 tick 启动原生吸管。"""
    return arm_eyedropper(popup_id=popup_id, rgb=rgb, context=context)


def poll_scratch_for_popup(
    popup_id: str,
    current: tuple[float, ...] | list[float],
    *,
    show_alpha: bool,
) -> tuple[bool, tuple[float, ...]]:
    """在拾色会话期间把 scratch 颜色同步回 ImGui 颜色缓冲。"""
    global _active_popup_id, _saw_eyedropper

    cur = tuple(float(c) for c in current)
    if _active_popup_id != popup_id:
        return False, cur

    if _wait_mouse_release:
        return False, cur

    running = is_eyedropper_modal_running(bpy.context.window)
    if running:
        _saw_eyedropper = True

    if not _saw_eyedropper:
        if not running:
            clear_eyedropper_session()
        return False, cur

    scratch = _get_scratch()
    rgb = tuple(float(scratch.color[i]) for i in range(3))
    alpha = float(cur[3]) if show_alpha and len(cur) >= 4 else 1.0
    new_col = (*rgb, alpha) if show_alpha else (*rgb, 1.0)

    if not running:
        clear_eyedropper_session()

    if new_col != cur:
        return True, new_col
    return False, cur


_CLASSES = (BAS_ColorPickerScratch,)
register_classes, unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register() -> None:
    register_classes()
    bpy.types.WindowManager.bas_color_picker_scratch = bpy.props.PointerProperty(type=BAS_ColorPickerScratch)


def unregister() -> None:
    clear_eyedropper_session()
    del bpy.types.WindowManager.bas_color_picker_scratch
    unregister_classes()
