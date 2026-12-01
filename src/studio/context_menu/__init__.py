"""上下文菜单系统：统一的上下文菜单实现。

提供三层架构：
- 核心层：MenuItem, ContextMenuRenderer
- 管理层：ContextMenuManager
- 提供者层：MenuProvider, ImageToolMenuProvider, HistoryItemMenuProvider

使用示例：
    from studio.context_menu import ContextMenuManager, ImageToolMenuProvider

    # 在 __init__ 中创建管理器
    self._ctx_menu = ContextMenuManager(
        popup_id="##MyMenu",
        provider=ImageToolMenuProvider()
    )

    # 在右键点击时请求打开
    if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
        self._ctx_menu.request_open(context_data)

    # 每帧调用绘制
    self._ctx_menu.draw(app)
"""

from .core import MenuItem, ContextMenuRenderer
from .manager import ContextMenuManager
from .providers.base import MenuProvider
from .providers.image_tool import ImageToolMenuProvider
from .providers.history import HistoryItemMenuProvider

__all__ = [
    "MenuItem",
    "ContextMenuRenderer",
    "ContextMenuManager",
    "MenuProvider",
    "ImageToolMenuProvider",
    "HistoryItemMenuProvider",
]
