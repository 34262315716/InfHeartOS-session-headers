"""对话里的"此处已压缩"分隔线: 标出模型记忆被摘要替换的位置, 点击展开摘要。

上下文压缩只改发给模型的记忆 (``session.api_messages``), transcript 与界面不变,
用户因此察觉不到模型"忘了"更早的对话。分隔线画在最近一次压缩记录锚定的
transcript 消息之前: 其上方的消息模型只通过摘要看到, 其下方原文仍在。锚点
消息被删除时记忆重建会退回完整历史, 此时不画分隔线。

``latest_compaction_anchor`` / ``compaction_label`` 不依赖 imgui, 便于测试。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from ...gui.app.themes import get_theme
from ....i18n import _T

if TYPE_CHECKING:
    from ..transcript import Message
    from ...gui.app.app import AIStudio

# 展开时最多显示的摘要字符数; 完整摘要仍在会话文件里。
MAX_SUMMARY_DISPLAY_CHARS = 4000
_LINE_GAP = 10.0
_INDENT = 14.0


def latest_compaction_anchor(
    compactions: Sequence[dict],
    messages: Sequence["Message"],
) -> tuple[int, dict] | None:
    """(首条仍在模型记忆里的 transcript 消息下标, 最近一次压缩记录); 无可标注位置时为 None。"""
    if not compactions:
        return None
    latest = compactions[-1]
    boundary = str(latest.get("boundary_message_id") or "")
    if not boundary:
        return None
    for index, message in enumerate(messages):
        if message.message_id == boundary:
            return index, latest
    return None


def compaction_label(record: dict) -> str:
    """分隔线上的一句话: 替换条数 + 摘要方式。"""
    count = int(record.get("replaced_messages") or 0)
    method = str(record.get("method") or "digest")
    if count == 1:
        head = _T("1 earlier message was compacted into a summary")
    else:
        head = _T("{count} earlier messages were compacted into a summary").format(count=count)
    if method == "digest":
        head += " · " + _T("offline digest")
    return head


def compaction_details(record: dict) -> str:
    """悬停提示: token 变化与操作说明。"""
    before = int(record.get("tokens_before") or 0)
    after = int(record.get("tokens_after") or 0)
    lines = []
    if before or after:
        lines.append(_T("Model memory: about {before} → {after} tokens").format(before=f"{before:,}", after=f"{after:,}"))
    lines.append(_T("Messages above this line reach the model only through the summary; the original text stays in this conversation."))
    lines.append(_T("Click to show or hide the summary."))
    return "\n".join(lines)


class CompactionMarkerView:
    """每个消息列表一份; 展开状态属于视图, 换到另一条压缩记录时收起。"""

    def __init__(self) -> None:
        self.expanded = False
        self._record_id = ""

    def sync(self, record: dict | None) -> bool:
        """跟随最近一次压缩记录; 记录变化时返回 True (调用方据此清掉消息高度缓存)。"""
        record_id = str(record.get("id") or "") if record is not None else ""
        if record_id == self._record_id:
            return False
        self._record_id = record_id
        self.expanded = False
        return True

    def draw(self, app: "AIStudio", record: dict, width: float) -> None:
        theme = get_theme()
        dl = imgui.get_window_draw_list()
        origin = imgui.get_cursor_screen_pos()
        fm = app.font_manager
        imgui.push_font(fm.medium_font, imgui.get_font_size() * 0.86)
        try:
            label = compaction_label(record)
            text_w, text_h = imgui.calc_text_size(label)
            row_h = text_h + 8.0
            imgui.invisible_button("##CompactionMarker", (max(1.0, width), row_h))
            hovered = imgui.is_item_hovered()
            if imgui.is_item_clicked():
                self.expanded = not self.expanded
            color = theme.palette.text if hovered else theme.palette.text_muted
            line_color = imgui.get_color_u32(theme.palette.divider)
            cy = origin[1] + row_h * 0.5
            text_x = origin[0] + max(0.0, (width - text_w) * 0.5)
            if text_x - _LINE_GAP > origin[0]:
                dl.add_line((origin[0], cy), (text_x - _LINE_GAP, cy), line_color, 1.0)
            dl.add_line((text_x + text_w + _LINE_GAP, cy), (origin[0] + width, cy), line_color, 1.0)
            dl.add_text((text_x, origin[1] + 4.0), imgui.get_color_u32(color), label)
            if hovered:
                request_item_tooltip(compaction_details(record))
        finally:
            imgui.pop_font()
        if not self.expanded:
            return
        summary = str(record.get("summary") or "").strip()
        if len(summary) > MAX_SUMMARY_DISPLAY_CHARS:
            summary = summary[:MAX_SUMMARY_DISPLAY_CHARS].rstrip() + "\n… (truncated)"
        imgui.dummy((0, 4.0))
        imgui.indent(_INDENT)
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        try:
            imgui.text_wrapped(summary or _T("(empty summary)"))
        finally:
            imgui.pop_style_color()
            imgui.unindent(_INDENT)


__all__ = [
    "MAX_SUMMARY_DISPLAY_CHARS",
    "CompactionMarkerView",
    "compaction_details",
    "compaction_label",
    "latest_compaction_anchor",
]
