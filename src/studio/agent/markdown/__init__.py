"""Agent 消息 markdown 渲染模块。

用法:
    view = MarkdownView()          # 每个面板/视图一份(布局缓存按换行宽度隔离)
    view.draw(app, text)           # 在当前 imgui 光标处渲染
    view.measure(app, text, w)     # 预取内容高度(用于先画底再画内容)
"""

from .renderer import MarkdownView

__all__ = ["MarkdownView"]
