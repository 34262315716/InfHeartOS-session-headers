"""将默认「3D View Tool: Select Box」键位展开为 WorkSpaceTool.bl_keymap 元组，并前置自定义项。

设计要点：
- 自定义 LMB 绑定使用 CLICK 和 CLICK_DRAG，而非 PRESS，
  这样 Blender 会优先派发 PRESS 给 gizmo，避免 “鼠标不在 gizmo 上也触发拖动” 的问题。
- 不要用单独的 alt+CLICK_DRAG：会与 “按住 Alt 拖 Gizmo” 冲突；无修饰的 CLICK_DRAG 使用 any=True，
  以便 Alt（及 Alt+Shift）仍走同一 operator，由事件上的 modifier 分支处理。
- 保留 DOUBLE_CLICK 自定义绑定；跳过默认同类绑定避免重复。
"""
from __future__ import annotations

import bpy

_CUSTOM_PREFIX = (
    (
        "bas.transform_pro_lmb_click",
        {"type": "LEFTMOUSE", "value": "CLICK"},
        {"properties": []},
    ),
    (
        "bas.transform_pro_lmb_click",
        {"type": "LEFTMOUSE", "value": "CLICK", "shift": True},
        {"properties": []},
    ),
    # Alt+click picks which axis of the object points up when it is placed (from the old place tool).
    (
        "bas.show_place_axis",
        {"type": "LEFTMOUSE", "value": "CLICK", "alt": True},
        {"properties": []},
    ),
    (
        "bas.transform_pro_lmb_drag",
        {"type": "LEFTMOUSE", "value": "CLICK_DRAG", "shift": True},
        {"properties": []},
    ),
    (
        "bas.transform_pro_lmb_drag",
        {"type": "LEFTMOUSE", "value": "CLICK_DRAG", "any": True},
        {"properties": []},
    ),
    (
        "bas.transform_pro_mode_doubleclick",
        {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK"},
        {"properties": []},
    ),
    (
        "bas.transform_pro_mode_doubleclick",
        {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK", "ctrl": True},
        {"properties": []},
    ),
    (
        "bas.transform_pro_mode_doubleclick",
        {"type": "LEFTMOUSE", "value": "DOUBLE_CLICK", "shift": True},
        {"properties": []},
    ),
    # A right-click remembers what lies under it, then passes on: the object context menu offers to unlock it.
    (
        "bas.lock_pointer_probe",
        {"type": "RIGHTMOUSE", "value": "PRESS", "any": True},
        {"properties": []},
    ),
    # Board mode: arrows nudge selected boards a pixel, ten with Shift; elsewhere they pass on.
    *(
        ("bas.board_nudge", {"type": key, "value": "PRESS", "repeat": True, **({"shift": True} if large else {})},
         {"properties": [("direction", direction), ("large", large)]})
        for key, direction in (("LEFT_ARROW", "LEFT"), ("RIGHT_ARROW", "RIGHT"), ("UP_ARROW", "UP"),
                               ("DOWN_ARROW", "DOWN"))
        for large in (False, True)
    ),
)


def _kmi_to_tool_tuple(kmi: bpy.types.KeyMapItem) -> tuple:
    ev: dict = {"type": kmi.type, "value": kmi.value}
    if kmi.repeat:
        ev["repeat"] = True
    if kmi.any:
        ev["any"] = True
    for name in ("shift", "ctrl", "alt", "oskey"):
        if getattr(kmi, name, False):
            ev[name] = True
    km = getattr(kmi, "key_modifier", "NONE")
    if km and km != "NONE":
        ev["key_modifier"] = km
    direction = getattr(kmi, "direction", "AUTO")
    if direction and direction != "AUTO":
        ev["direction"] = direction

    props = []
    props_rna = kmi.properties
    if props_rna is not None:
        for key in props_rna.keys():
            try:
                props.append((key, props_rna[key]))
            except Exception:
                pass
    return (kmi.idname, ev, {"properties": props})


_SKIP_LMB_VALUES = {"CLICK", "CLICK_DRAG", "DOUBLE_CLICK", "PRESS"}


def build_transform_pro_object_bl_keymap() -> tuple:
    entries = list(_CUSTOM_PREFIX)
    try:
        wm = bpy.context.window_manager
    except (AttributeError, ReferenceError):
        return tuple(entries)
    kc = wm.keyconfigs.default
    km = None
    for cand in kc.keymaps:
        if cand.name == "3D View Tool: Select Box":
            km = cand
            break
    if km is None:
        return tuple(entries)
    for kmi in km.keymap_items:
        if not kmi.active:
            continue
        if kmi.type == "LEFTMOUSE" and kmi.value in _SKIP_LMB_VALUES:
            continue
        entries.append(_kmi_to_tool_tuple(kmi))
    return tuple(entries)
