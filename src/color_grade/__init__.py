import bpy

modules = [
    "properties",
    "scene_window",
    "preset",
    "image_input",
    "session",
    "operators",
    "panels",
    "handlers",
]

reg, unreg = bpy.utils.register_submodule_factory(__package__, modules)


def register():
    reg()


def unregister():
    unreg()

