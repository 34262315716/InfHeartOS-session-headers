from . import custom_gizmo, gzg, op, stretch, stretch_gzg, tool
from ..transform_tool import board_stretch_gzg
from ..utils import stretch_state


def register():
    custom_gizmo.register()
    op.register()
    stretch.register()
    gzg.register()
    stretch_gzg.register()
    # Board mode's stretch handles draw with this package's stretch gizmo type.
    board_stretch_gzg.register()
    tool.register()


def unregister():
    tool.unregister()
    board_stretch_gzg.unregister()
    stretch_gzg.unregister()
    gzg.unregister()
    stretch_state.reset()
    stretch.unregister()
    op.unregister()
    custom_gizmo.unregister()
