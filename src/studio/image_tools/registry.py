from collections import OrderedDict

from .base import Tool


class ImageToolRegistry:
    """参考图工具注册表

    统一管理所有 ImageTool 实例，保证注册顺序即为菜单显示顺序。
    """

    _tools: list[Tool] = []
    _post_process_tool_names: dict[str, str] = {
        "RemoveBackground": "remove_background",
    }

    @classmethod
    def register(cls, tool: Tool) -> None:
        if any(t.name == tool.name for t in cls._tools):
            return
        cls._tools.append(tool)

    @classmethod
    def get_tools(cls) -> list[Tool]:
        return list(cls._tools)

    @classmethod
    def get_tool(cls, name: str) -> Tool | None:
        """按名称查找工具"""
        for tool in cls._tools:
            if tool.name == name:
                return tool
        return None

    @classmethod
    def get_post_process_tool(cls, post_process: str) -> Tool | None:
        tool_name = cls._post_process_tool_names.get(post_process, "")
        if not tool_name:
            return None
        return cls.get_tool(tool_name)

    @classmethod
    def get_post_process_action(cls, post_process: str) -> str:
        return cls._post_process_tool_names.get(post_process, "")

    @classmethod
    def get_tools_grouped(cls) -> list[tuple[str, list[Tool]]]:
        """按 category 分组返回工具，保持注册顺序"""
        groups: OrderedDict[str, list[Tool]] = OrderedDict()
        for tool in cls._tools:
            groups.setdefault(tool.category, []).append(tool)
        return list(groups.items())

    @classmethod
    def clear(cls) -> None:
        cls._tools.clear()
