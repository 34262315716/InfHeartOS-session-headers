# panels/ — 从 studio.py 拆出的面板 UI 组件

from .bubble import Bubble, BubbleMessage, BubbleLogger
from .store import StorePanel
from .settings_panel import SettingsPanel
from .history_panel import HistoryPanel
from .sidebar_panel import SidebarPanel
from .generation_panel import GenerationPanel
from .widget_hooks import WidgetHooks
from .app import AIStudio
from .types import AIStudioPanelType
from .utils import get_tool_panel_width, get_sidebar_width, get_header_panel_height, open_dir, open_path

__all__ = [
    "Bubble",
    "BubbleMessage",
    "BubbleLogger",
    "StorePanel",
    "SettingsPanel",
    "HistoryPanel",
    "SidebarPanel",
    "GenerationPanel",
    "WidgetHooks",
    "AIStudio",
    "AIStudioPanelType",
    "get_tool_panel_width",
    "get_sidebar_width",
    "get_header_panel_height",
    "open_dir",
    "open_path",
]
