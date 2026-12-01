import os

import bpy
import bpy.utils.previews

from ..utils.assets import BLENDER_ICONS_ROOT

previews_icons = None  # 用于存所有的缩略图
BLENDER_ICON_PATH = BLENDER_ICONS_ROOT
thumbnail_suffix = {".png"}  # 本图标库只接收 PNG


def get_dat_icon(name):
    return os.path.normpath(os.path.join(os.path.dirname(__file__), name))


def get_icon(name) -> int:
    """获取图标
    """
    global previews_icons
    if not previews_icons:
        load_icons()
    icon = previews_icons.get(name)
    if icon is None:
        raise KeyError(f"未找到 Blender UI 图标: {name}")
    return icon.icon_id


def load_icons():
    """预加载图标
    在启动blender或是启用插件时加载图标
    """
    global previews_icons
    previews_icons = bpy.utils.previews.new()
    for icon_path in BLENDER_ICON_PATH.rglob("*"):
        if not icon_path.is_file() or icon_path.suffix.lower() not in thumbnail_suffix:
            continue
        name = icon_path.stem.lower()
        if name in previews_icons:
            raise ValueError(f"Blender UI 图标名称重复: {name}")
        previews_icons.load(name, str(icon_path), "IMAGE")


def clear_icons():
    global previews_icons
    if previews_icons:
        previews_icons.clear()
        bpy.utils.previews.remove(previews_icons)
    previews_icons = None


def check_icons_is_ready():
    global previews_icons
    if previews_icons:
        try:
            for key, icon in previews_icons.items():
                icon.reload()
        except Exception as e:
            print("尝试重载图标错误")
            print(e.args)


def register():
    load_icons()
    bpy.app.timers.register(check_icons_is_ready, first_interval=2)


def unregister():
    if bpy.app.timers.is_registered(check_icons_is_ready):
        bpy.app.timers.unregister(check_icons_is_ready)
    clear_icons()
