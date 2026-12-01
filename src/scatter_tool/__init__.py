"""PlaceHelper scatter_tool migrated: BAS Scatter workspace tool."""
from . import icons, op, tool


def register():
    icons.register()
    op.register()
    tool.register()


def unregister():
    tool.unregister()
    op.unregister()
    icons.unregister()
