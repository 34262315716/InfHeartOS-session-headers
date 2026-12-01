"""菜单提供者基类：定义上下文菜单提供者的接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..core import MenuItem
    from ...studio import AIStudio


class MenuProvider(ABC):
    """上下文菜单提供者接口。

    所有上下文菜单提供者都应继承此类，实现 get_menu_items() 方法。
    """

    @abstractmethod
    def get_menu_items(self, context: Any, app: "AIStudio") -> list["MenuItem"]:
        """根据上下文返回菜单项列表。

        Args:
            context: 上下文对象，类型由具体实现决定
            app: AIStudio 实例

        Returns:
            菜单项列表
        """
        pass

    def on_item_clicked(self, item: "MenuItem", context: Any, app: "AIStudio"):
        """菜单项被点击时的回调。

        默认实现：调用 item.execute(context, app)。
        子类可以覆写此方法以实现自定义行为。

        Args:
            item: 被点击的菜单项
            context: 上下文对象
            app: AIStudio 实例
        """
        if item.execute:
            try:
                item.execute(context, app)
            except Exception:
                from ....logger import logger

                logger.exception("Context menu action failed: %s", getattr(item, "name", item))
                push_error = getattr(app, "push_error_message", None)
                if callable(push_error):
                    push_error("Action failed")

    def draw_tools(self, app: "AIStudio"):
        """在 popup 外每帧调用，用于绘制工具的附属弹窗。

        例如：ImageTool 的 EditTextPanel 等附属弹窗需要在 popup 外绘制。
        默认实现为空，子类按需覆写。

        Args:
            app: AIStudio 实例
        """
        pass
