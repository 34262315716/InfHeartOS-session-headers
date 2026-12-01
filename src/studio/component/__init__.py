from .board_navigation import BoardNavigation
from .tool_bar import ToolBar
from .world_env_panel import WorldEnvPanel


class Component(ToolBar, BoardNavigation, WorldEnvPanel):
    ...
