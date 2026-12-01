"""消息块渲染: 用户气泡 / 思考(折叠) / 工具卡片 / 正文 / 错误 + 滚动跟随。

参考主流 agent 客户端的块模型:
  - 思考块默认收缩, 头部显示 "思考中… Ns / 已思考 Ns", 点击展开原文;
  - 工具卡片显示状态点(运行中脉冲/成功/失败)与工具名, 展开看参数与结果;
  - 贴底自动滚动: 用户上滚即锁定, 显示"跳到最新"悬浮按钮。
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import ntpath
import time
import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import bpy
from slimgui import imgui

from .token_usage import usage_view
from ..usage import UsageLedger
from ...gui.components.token_usage import TokenUsageFonts, TokenUsageState, draw_usage_row

from ...gui.tooltip import request_item_tooltip
from ...gui.typography import chat_text_base

from ...gui.app.themes import get_theme
from ...gui.app.style_scopes import push_button_selected, push_text_input
from ...gui.paint import (
    draw_ellipsized_text,
    draw_smooth_rect,
    draw_smooth_rect_filled,
)
from ...gui.texture import TexturePool
from ...gui.video_preview import VideoThumbnailCache, calc_video_hover_preview_size
from ...gui.widgets import CustomWidgets, mouse_hovering_rect
from ...gui.task_status_text import task_state_text
from ... import task_status
from ....i18n import _T
from ....i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ....logger import logger
from ....utils import get_pref
from ....utils.mp4_info import MP4Info, get_mp4_info
from ..config import OFFICIAL_PROVIDER_NAME
from ..markdown import MarkdownView
from ..markdown.layout import wrap_plain_text
from ..messages import display_reference_kind as classify_reference_attachment, is_reference_model, is_reference_video
from ..attachment_inputs import transcript_attachment_payload
from ..project_context import capture_guard
from ..terminal_errors import (output_limit_model, quota_exhausted_error, terminal_error_details,
                               terminal_error_projection)
from ...gui.asset_drag import asset_drag_source
from ...gui.tooltip import draw_text_tooltip
from ...gui.scene_surfaces import scene_button
from ...core.asset_list import MediaType
from ...core.media_formats import MEDIA_FORMATS
from .conversation_summary import (
    execution_steps, execution_status, header_columns, tool_phase, tool_phase_label, unique_assets,
)
from ..tools.demo_tools import DEMONSTRATE_TOOL, parse_demo
from ..visibility.demo import DemoStep
from ..tools.guide_tools import CONTROL_NAMES, POINT_TO_TOOL, TRY_SOURCE, parse_steps
from ..visibility.actions import editor_label, render as render_phrase, steps_phrase, tool_card_phrase
from ..visibility.presence import PRESENCE, GuideStep
from .compaction_marker import CompactionMarkerView, latest_compaction_anchor
from .conversation_layout import MessageReferencesView
from .selectable_text import SelectablePlainText
from .media_cards import MediaCardsView
from .message_asset_links import MessageAssetLinks
from .game_chat_style import ChatMarkdownView, chat_body_font, chat_font, draw_chat_bubble, scaled_chat_font
from .chat_palette import chat_visuals
from .text_selection import TextSelectionController
from ..roles import active_locale
from ..speaker_identity import default_speaker_avatar, display_speaker_name
from .speaker_avatar import speaker_texture
from .question_state import split_recommended_label
from .suggestion_chips import SuggestionChip, draw_suggestion_chips
from .suggestion_discovery import draw_suggestion_request, latest_request_index, request_slot_width
from ..transcript import (
    CheckpointBlock,
    ErrorBlock,
    FileBlock,
    ImageBlock,
    Message,
    PlanBlock,
    QuestionBlock,
    ReasoningBlock,
    RetryBlock,
    SubagentBlock,
    TextBlock,
    ToolCallBlock,
    is_runtime_speech,
)

if TYPE_CHECKING:
    from ...panels.app import AIStudio
    from ..sessions import Session

_HEADER_H = 38.0
_BUBBLE_PAD = 12.0
_ARGS_PREVIEW_LIMIT = 1200
_RESULT_PREVIEW_LIMIT = 2400
_EXPANDED_PAD_X = 12.0
_EXPANDED_PAD_Y = 8.0
_SCROLL_TO_END = 1_000_000.0

_VIDEO_FALLBACK_ICON = "generation/video"
_MP4_INFO_CACHE: dict[str, MP4Info | None] = {}

def _status_color(status):
    return chat_visuals()["success" if status == "success" else "danger" if status == "error" else "muted"]

# 状态 → 待翻译文案(渲染时经 task_state_text 转换; 避免每帧构造临时 dict)
_PLAN_STATUS_LABELS = {
    "waiting": task_status.WAITING_FOR_YOU,
    "approved": "Approved",
    "rejected": "Changes requested",
    "cancelled": task_status.CANCELLED,
    "error": task_status.FAILED,
}

_TODO_WRITE_TOOL = "todo_write"
_TODO_GLYPHS = {
    "completed": "✓",
    "in_progress": "●",
    "pending": "○",
    "cancelled": "✕",
}



def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… (+{len(text) - limit} chars)"


def _visual_groups(blocks):
    """Only consecutive media of the same kind share a visual group."""
    groups = []
    for block in blocks:
        if isinstance(block, (ImageBlock, FileBlock)):
            hint = getattr(block, "display_classification", ())
            kind = (hint[1] if isinstance(hint, (tuple, list)) and len(hint) == 2
                    and hint[0] == block.path and hint[1] else classify_reference_attachment(block.path))
            if groups and groups[-1][0] == kind:
                groups[-1][1].append(block)
            else:
                groups.append((kind, [block]))
        else:
            groups.append(("block", [block]))
    return groups


def _guide_step_name(step: GuideStep) -> str:
    """What a guide step points at, named as its chip names it."""
    if step.title:
        return step.title
    if step.kind == "control":
        return _T(CONTROL_NAMES.get(step.key, "Agent panel"), GUIDE_TCTX)
    if step.kind == "editor":
        return _T(editor_label(step.key))
    return step.key


def _asset_path_key(path):
    """Compare Windows paths without resolving or reading the filesystem."""
    return ntpath.normpath(str(path)).replace("\\", "/").casefold()


def checkpoint_notice(block: CheckpointBlock) -> str:
    """Why the task paused and how it continues."""
    official = block.provider == OFFICIAL_PROVIDER_NAME
    if block.reason == "recovery":
        # The marker counts the scene changes the exit or file switch left missing and uncertain.
        lost, _sep, unknown = block.marker.partition(":")
        return _T("The task was interrupted and the file was reopened: {lost} scene changes were not saved and "
                  "are probably missing, and {unknown} may or may not have run. Continuing checks the scene "
                  "first and redoes only what is missing.").format(lost=lost or "0", unknown=unknown or "0")
    if block.reason == "file_switch":
        return _T("Another file was opened, so the task paused here. It continues when this file is open again; "
                  "changes that were not saved are checked first.")
    if block.reason == "token_limit":
        # The marker is the limit in tokens; the setting is in thousands.
        thousands = int(block.marker) // 1000 if block.marker.isdigit() else 0
        return _T("The task used its token limit of {limit} thousand tokens and paused. A token limit is not a "
                  "spending limit: what a token costs depends on the model. Continuing allows another "
                  "{limit} thousand tokens.").format(limit=thousands)
    if block.reason == "service_busy":
        return _T("The model service stayed busy, so the task paused. It is not finished; "
                  "continue when the service is available.")
    if block.reason == "no_progress":
        return _T("The last {rounds} tool rounds made no visible progress (repeated failures or the same call), "
                  "so the task paused. Add guidance if needed, then continue.").format(rounds=block.rounds)
    if block.reason == "balance":
        return (_T("Genesis CP ran out, so the task paused. It continues by itself after you exchange more.")
                if official else
                _T("The model service's quota ran out, so the task paused. It retries every 30 minutes, "
                   "and continues at once after you change the model or key."))
    if block.reason == "auth":
        return (_T("Your sign-in expired, so the task paused. It continues by itself after you sign in again.")
                if official else
                _T("The model service rejected the API key, so the task paused. It continues by itself "
                   "after you update the key in Models & Services."))
    return _T("Paused after {rounds} tool rounds. The task is not finished; "
              "continuing allows up to {rounds} more.").format(rounds=block.rounds)


# Notices draw every frame; their wrapped text is reused while text, width and font stay the same.
_NOTICE_WRAPS: dict[tuple[str, int, float, int], str] = {}


def wrapped_notice(text: str) -> str:
    """``text`` broken into lines for the current width, wrapping CJK by character like chat Markdown."""
    width = max(1.0, imgui.get_content_region_avail()[0])
    key = (text, int(width), imgui.get_font_size(), id(imgui.get_font()))
    wrapped = _NOTICE_WRAPS.get(key)
    if wrapped is None:
        if len(_NOTICE_WRAPS) >= 64:
            _NOTICE_WRAPS.clear()
        wrapped = _NOTICE_WRAPS[key] = wrap_plain_text(text, width, lambda part: imgui.calc_text_size(part)[0])
    return wrapped


def retry_notice(block: RetryBlock, now: float) -> str:
    """What the round is waiting for and how long until its next attempt (at least 1 s while it waits).

    Once a pause has lasted two minutes, or its next wait is longer, the notice counts
    in minutes and says how long the task has been paused.
    """
    seconds = max(1, math.ceil(block.retry_at - now)) if block.retry_at else 0
    if block.paused and (seconds > 120 or (block.paused_at and now - block.paused_at >= 120)):
        elapsed = max(1, round((now - block.paused_at) / 60)) if block.paused_at else 1
        text = (_T("The model service is busy, so the task has been paused for {elapsed} min. "
                   "Retrying automatically in {minutes} min.") if block.busy else
                _T("The model service is unavailable, so the task has been paused for {elapsed} min. "
                   "Retrying automatically in {minutes} min."))
        return text.format(elapsed=elapsed, minutes=math.ceil(seconds / 60))
    if block.paused:
        text = (_T("The model service is busy, so the task is paused. Retrying automatically in {seconds} s.")
                if block.busy else
                _T("The model service is unavailable, so the task is paused. Retrying automatically in {seconds} s."))
        return text.format(seconds=seconds)
    text = (_T("The model service is busy. Retrying in {seconds} s ({attempt}/{limit})…") if block.busy
            else _T("Retrying in {seconds} s ({attempt}/{limit})…"))
    return text.format(seconds=seconds, attempt=block.attempt, limit=block.limit)


class MessageListView:
    """消息滚动区内容。每个面板实例一份(折叠/滚动状态属于视图, 不属于会话)。"""

    def __init__(self):
        self._expanded: dict[tuple[str, int], bool] = {}
        self._markdown = MarkdownView()
        self._chat_markdown = ChatMarkdownView()
        self._user_chat_markdown = ChatMarkdownView(user=True)
        self._stick_bottom = True
        self._jump_to_latest_pending = False
        self._jump_press_active = False
        self._last_version = -1
        self._last_scroll_y: float | None = None
        self._chat_scale = 1.0
        self._reading_anchor: tuple[int, int, float] | None = None
        self._pending_reading_anchor: tuple[int, int, float] | None = None
        self._scrollbar_drag_active = False
        self._scroll_restore_pending = True
        self._scroll_restore_frames = 0
        self._pending_delete: int | None = None
        self._pending_retry: int | None = None
        # 底部悬浮层(如排队消息搁板)占用的高度, 由面板每帧设置;
        # "跳到最新"按钮据此上移, 与其它悬浮层塔式堆叠而非互相遮挡。
        self.bottom_overlay_offset = 0.0
        self._allow_delete = True
        self._inspect_subagent: Callable[[str], None] | None = None
        self._is_subagent_open: Callable[[str], bool] | None = None
        # 消息高度缓存: 屏幕外的消息用 dummy 占位跳过整套绘制代码。
        # 可见消息每帧都会重录高度, 屏幕外的旧值即使轻微失真也会在滚入视口时自愈。
        self._msg_heights: dict[int, float] = {}
        self._token_usage_state = TokenUsageState()
        self._usage_ledger: UsageLedger | None = None
        self._usage_scroll_y: float | None = None
        self._token_usage_views: dict[str, tuple] = {}
        self._hcache_sig: tuple | None = None
        self._height_messages: tuple[Message, ...] = ()
        self._height_version = -1
        self._height_theme = None
        self._height_font = None
        self._drawing_message_index: int | None = None
        self._card_result_revision = None
        self._layout_width: float | None = None
        self._last_content_width: float | None = None
        self._layout_width_dragging = False
        # todo_write results are immutable between transcript updates in the
        # normal agent flow.  Keep the parsed checklist keyed by block uid and
        # result object identity so scrolling does not repeat JSON decoding.
        self._todo_cache: dict[int, tuple[str, object, list[dict] | None]] = {}
        # A finished point_to's steps, parsed once per arguments object, and where its
        # "Show me again" was drawn (native checks click it), by block uid.
        self._guide_cache: dict[int, tuple[str, tuple[GuideStep, ...]]] = {}
        # A demonstrate call's title and steps by block uid, decoded once.
        self._demo_cache: dict[int, tuple[str, tuple[str, tuple[DemoStep, ...]] | tuple]] = {}
        self.guide_replay_rects: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        # Where "You followed it through" was drawn, by block uid (native checks read it).
        self.guide_followed_rects: dict[int, tuple[tuple[float, float], tuple[float, float]]] = {}
        # A finished demonstrate's "Watch again" and "Try it yourself", by block uid.
        self.demo_replay_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        # 最近一次上下文压缩的分隔线; 展开状态属于视图。
        self._compaction_marker = CompactionMarkerView()
        self._media_cards = MediaCardsView()
        self._references = {}
        self._plain_texts = {}
        # Selectable views for read-only text outside reply bubbles (thinking,
        # plans, errors, questions, checklists, notices), by selection key.
        self._static_texts: dict[tuple, SelectablePlainText] = {}
        self._drawing_message: Message | None = None
        self._text_selection = TextSelectionController()
        self._execution_cache = {}
        self._error_projection: dict[int, tuple[str, ...] | None] = {}
        self._error_projection_sig: tuple | None = None
        self._render_run_id = ""
        self._render_run_error = ""
        self._asset_cache = {}
        self._linked_assets = MessageAssetLinks()
        self._session_id = ""
        self._activity_target_id = ""
        self._visible_activity_messages = frozenset()
        self.suggestion_request_rects = {}
        self.message_action_rects = {}
        # Utilities occupy a fixed side slot in the header / first bubble;
        # their visibility and popup state never reserve another transcript row.
        self._message_header_continuations: set[int] = set()
        self._header_group_version = -1
        self._action_focus_index: int | None = None
        self._action_focus_message: Message | None = None
        self._suggestion_request_index = None
        # The message a running turn is still writing; -1 when no turn runs.
        self._live_message_index = -1
        self._suggestion_request_enabled = False
        self._suggestion_execution_enabled = False
        self._suggestion_request_service = None
        self._suggestion_dispatch_pending = set()
        self._suggestion_dispatch_errors = {}

    def reveal_message(self, message_id: str) -> None:
        """Scroll to a frozen run's result, never to a mutable row index."""
        self._activity_target_id = message_id
        self._stick_bottom = False
        self._scroll_restore_pending = False
        self._last_scroll_y = None

    def jump_to_latest(self) -> None:
        """Follow the newest content, as the Jump to latest button does."""
        self._activity_target_id = ""
        self._stick_bottom = True
        self._jump_to_latest_pending = True

    def pause_media(self) -> None:
        self._media_cards.close()

    def close(self) -> None:
        self.pause_media()
        self._references.clear()
        self._plain_texts.clear()
        self._static_texts.clear()
        self._text_selection.clear()
        self._execution_cache.clear()
        self._error_projection.clear()
        self._error_projection_sig = None
        self._render_run_id = ""
        self._render_run_error = ""
        self._asset_cache.clear()
        self._linked_assets.close()
        self._chat_markdown.clear()
        self._user_chat_markdown.clear()
        self._activity_target_id = ""
        self._visible_activity_messages = frozenset()
        self.suggestion_request_rects.clear()
        self.message_action_rects.clear()
        self._message_header_continuations.clear()
        self._header_group_version = -1
        self._action_focus_index = None
        self._action_focus_message = None
        self._suggestion_dispatch_errors.clear()
        self._suggestion_request_index = None
        self._live_message_index = -1
        self._suggestion_request_service = None

    def on_session_switch(self) -> None:
        self.close()
        self._stick_bottom = True
        self._last_version = -1
        self._last_scroll_y = None
        self._scrollbar_drag_active = False
        self._jump_to_latest_pending = False
        self._jump_press_active = False
        self._scroll_restore_pending = True
        self._scroll_restore_frames = 0
        self._pending_delete = None
        self._pending_retry = None
        self._msg_heights.clear()
        self._hcache_sig = None
        self._height_messages = ()
        self._height_version = -1
        self._height_theme = None
        self._height_font = None
        self._drawing_message_index = None
        self._layout_width = None
        self._last_content_width = None
        self._layout_width_dragging = False
        self._todo_cache.clear()
        self._guide_cache.clear()
        self._demo_cache.clear()
        self.guide_replay_rects.clear()
        self.guide_followed_rects.clear()
        self.demo_replay_rects.clear()

    @property
    def scroll_restore_pending(self) -> bool:
        return self._scroll_restore_pending

    def prepare_scroll_restore(self) -> None:
        """Set the next child scroll before BeginChild when reopening."""
        if not self._scroll_restore_pending:
            return
        target = (
            _SCROLL_TO_END
            if self._stick_bottom or self._last_scroll_y is None
            else max(0.0, self._last_scroll_y)
        )
        imgui.set_next_window_scroll((-1.0, target))

    def draw_scroll_restore_cover(self) -> None:
        """Hide the unpositioned first layout frame of a recreated child."""
        if not self._scroll_restore_pending:
            return
        pmin = imgui.get_window_pos()
        size = imgui.get_window_size()
        pmax = (pmin[0] + size[0], pmin[1] + size[1])
        theme = get_theme()
        draw_smooth_rect_filled(
            imgui.get_foreground_draw_list(),
            pmin,
            pmax,
            imgui.color_convert_float4_to_u32(chat_visuals(theme)["canvas"]),
            theme.radius.card,
            target="surfaces",
        )

    # ------------------------------------------------------------------
    def draw(
        self,
        app: "AIStudio",
        session: "Session",
        *,
        inspect_subagent: Callable[[str], None] | None = None,
        is_subagent_open: Callable[[str], bool] | None = None,
        footer: Callable[[], None] | None = None,
    ) -> None:
        """在当前(可滚动)子窗口内绘制消息列表。

        ``footer`` draws after the newest message, inside the extent that
        following the latest and Jump to latest keep in view.
        """
        from ..runtime.service import AgentService
        from ..runtime.activity_records import activity_message_id, activity_run_id

        service = AgentService.get_instance()
        self._usage_ledger = session.usage
        if self._session_id != session.id:
            self._token_usage_views.clear()
            self._token_usage_state.expanded.clear()
            self._reading_anchor = None
            self._pending_reading_anchor = None
        chat_scale = get_pref().agent_chat_font_percent / 100.0
        if chat_scale != self._chat_scale and not self._stick_bottom:
            self._pending_reading_anchor = self._reading_anchor
        reading_anchor = self._pending_reading_anchor
        self._chat_scale = chat_scale
        self.suggestion_request_rects.clear()
        self.message_action_rects.clear()
        self._suggestion_request_service = service
        self._text_selection.begin_frame()
        self._session_id = session.id
        workspace = getattr(app, "card_workspace", None)
        revision = getattr(workspace, "result_revision", None)
        if revision != self._card_result_revision:
            self._card_result_revision = revision
            self._msg_heights.clear()
        self._inspect_subagent = inspect_subagent
        self._is_subagent_open = is_subagent_open
        actual_width = max(1.0, imgui.get_content_region_avail()[0])
        if self._layout_width is None:
            self._layout_width = actual_width
        elif imgui.get_io().mouse_down[0]:
            if (
                self._last_content_width is not None
                and abs(actual_width - self._last_content_width) >= 0.5
            ):
                self._layout_width_dragging = True
        elif self._layout_width_dragging:
            # Keep line wrapping fixed throughout a live window resize. Commit
            # the final width only after release so text and its action row do
            # not move up and down at every wrap threshold while dragging.
            self._layout_width = actual_width
            self._layout_width_dragging = False
        else:
            self._layout_width = actual_width
        self._last_content_width = actual_width
        # 运行中的回合还在往 transcript/api_messages 写入, 此时禁止删除。
        self._allow_delete = not (
            service.is_running(session.id)
            or session.run_status == "running"
            or service.is_waiting_for_user(session.id)
        )
        self._allow_retry = self._allow_delete and service.session_matches_current_project(session.id)
        self._suggestion_execution_enabled = not service.conversation_execution_error(session.id)
        self._suggestion_request_enabled = (self._allow_retry and self._suggestion_execution_enabled
                                            and not session.has_pending_interaction())

        # File validation completes off-thread. Invalidate virtualized message
        # heights as well, so a newly ready card is not hidden behind a dummy.
        if self._linked_assets.poll():
            self._asset_cache.clear()
            self._msg_heights.clear()
        transcript = session.transcript
        visible_results = set()
        observe_results = (not self._scroll_restore_pending
                           and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP)
                           and imgui.get_style().alpha >= .99)
        target_found = False
        with transcript.lock:
            version = transcript.version
            self._render_version = version
            messages = transcript.messages
            if (reading_anchor is not None and
                    (reading_anchor[0] >= len(messages) or id(messages[reading_anchor[0]]) != reading_anchor[1])):
                reading_anchor = None
                self._pending_reading_anchor = None
            previous_terminal = (self._render_run_id, self._render_run_error)
            self._render_run_id = activity_run_id(session)
            self._render_run_error = session.run_error if session.run_status in {"error", "interrupted"} else ""
            error_sig = (version, self._render_run_id, self._render_run_error)
            if error_sig != self._error_projection_sig:
                projection = terminal_error_projection(messages)
                if (projection != self._error_projection
                        or previous_terminal != (self._render_run_id, self._render_run_error)):
                    self._msg_heights.clear()
                self._error_projection = projection
                self._error_projection_sig = error_sig
            if (self._action_focus_index is not None
                    and (self._action_focus_index >= len(messages)
                         or messages[self._action_focus_index] is not self._action_focus_message)):
                self._action_focus_index = None
                self._action_focus_message = None
            if self._header_group_version != version:
                continuations = self._assistant_continuations_for(messages)
                for changed in continuations ^ self._message_header_continuations:
                    self._msg_heights.pop(changed, None)
                self._message_header_continuations = continuations
                self._header_group_version = version
            self._live_message_index = len(messages) - 1 if not self._allow_delete else -1
            request_index = latest_request_index(messages, kind=session.kind)
            if request_index != self._suggestion_request_index:
                self._msg_heights.pop(self._suggestion_request_index, None)
                self._msg_heights.pop(request_index, None)
                self._suggestion_request_index = request_index
            if not messages:
                self._draw_empty_hint(app)
            else:
                theme = get_theme()
                next_anchor = None
                spacing_y = imgui.get_style().item_spacing[1]
                with chat_font(app.font_manager, chat_scale):
                    spacing_unit = max(0.65, imgui.get_font_size() / 20.0)
                    chat_size = imgui.get_font_size()
                heights = self._msg_heights
                sig = (
                    int(self._layout_width),
                    int(imgui.get_font_size() * 2),
                    int(chat_size * 2),
                    self._allow_delete,
                    active_locale(),
                    id(imgui.get_font()),
                )
                self._sync_height_cache(messages, version, sig, theme, chat_body_font(app.font_manager))
                # 压缩分隔线画在锚点消息之前, 高度计入该消息; 换了压缩记录就重量。
                anchor = latest_compaction_anchor(session.compactions, messages)
                anchor_index, compaction = anchor if anchor is not None else (-1, None)
                if self._compaction_marker.sync(compaction):
                    heights.pop(anchor_index, None)
                for index, message in enumerate(messages):
                    if (reading_anchor is not None and index == reading_anchor[0]
                            and id(message) == reading_anchor[1]):
                        target = max(0.0, imgui.get_cursor_pos_y() - reading_anchor[2])
                        if abs(imgui.get_scroll_y() - target) <= 4.0:
                            self._pending_reading_anchor = None
                        else:
                            imgui.set_scroll_y(target)
                    h = heights.get(index)
                    next_message = messages[index + 1] if index + 1 < len(messages) else None
                    message_gap = self._message_gap_after(message, next_message, unit=spacing_unit)
                    message_id = activity_message_id(message)
                    if message_id and message_id == self._activity_target_id:
                        # Cached offscreen rows still have an accurate cursor
                        # position; requesting scroll does not force rendering.
                        imgui.set_scroll_from_pos_y(imgui.get_cursor_pos_y(), 0.1)
                        target_found = True
                    selected = self._text_selection.state.key
                    selecting_message = (
                        self._text_selection.state.dragging
                        and selected is not None and selected[1] == id(message)
                    )
                    menu_open = self._action_focus_message is message
                    if (h is not None and not imgui.is_rect_visible((1.0, h))
                            and not selecting_message and not menu_open):
                        # h includes the final widget's ordinary ItemSpacing.
                        # Do not add it again when a real row becomes a dummy.
                        imgui.dummy((1.0, max(0.0, h - spacing_y)))
                        self._finish_message_spacing(message_gap)
                        continue
                    imgui.push_id(index)
                    try:
                        y_start = imgui.get_cursor_pos_y()
                        if index == anchor_index and compaction is not None:
                            self._compaction_marker.draw(app, compaction, actual_width)
                            imgui.dummy((0, spacing_y))
                        screen_start = imgui.get_cursor_screen_pos()
                        self._drawing_message_index = index
                        self._drawing_message = message
                        try:
                            with scaled_chat_font(chat_scale):
                                if message.role == "user":
                                    self._draw_user_message(app, index, message)
                                else:
                                    self._draw_assistant_message(app, session.id, index, message)
                        finally:
                            self._drawing_message_index = None
                            self._drawing_message = None
                        heights[index] = imgui.get_cursor_pos_y() - y_start
                        if (reading_anchor is not None and index == reading_anchor[0]
                                and id(message) == reading_anchor[1]):
                            # Shrinking a tall reply can leave the saved pixel offset
                            # beyond its new end. Keep the same reply in view instead
                            # of silently advancing the reading anchor to its neighbour.
                            offset = max(reading_anchor[2], min(0.0,
                                imgui.get_text_line_height_with_spacing() - heights[index]))
                            if offset != reading_anchor[2]:
                                reading_anchor = (index, id(message), offset)
                                self._reading_anchor = self._pending_reading_anchor = reading_anchor
                                imgui.set_scroll_y(max(0.0, y_start - offset))
                        screen_end = imgui.get_cursor_screen_pos()
                        if (reading_anchor is None and next_anchor is None
                                and imgui.is_rect_visible(screen_start, screen_end)):
                            next_anchor = (index, id(message), y_start - imgui.get_scroll_y())
                        # Seeing an execution header above a long answer is not
                        # seeing its result. Require the message's final region.
                        result_start = (screen_start[0], max(screen_start[1], screen_end[1] - imgui.get_font_size() * 2))
                        if (message_id and observe_results and imgui.is_rect_visible(
                                result_start, (screen_start[0] + actual_width, screen_end[1]))):
                            visible_results.add(message_id)
                    finally:
                        # A draw-time exception must not leave the message ID
                        # on ImGui's stack for the next callback/frame.
                        imgui.pop_id()
                    self._finish_message_spacing(message_gap)
                if reading_anchor is None:
                    self._reading_anchor = next_anchor

        if footer is not None:
            footer()
        self._media_cards.finish_frame()
        self._visible_activity_messages = frozenset(visible_results)
        acknowledge = getattr(service, "acknowledge_activity_messages", None)
        if visible_results and callable(acknowledge):
            keys = acknowledge(session.id, visible_results)
            island = getattr(app, "activity_island", None)
            if island is not None and keys:
                for key in keys:
                    island._feed.acknowledge(key)
                island._next_poll = 0.0

        # 删除要等迭代结束后执行(service 内部会重建模型记忆并落盘)。
        if self._pending_delete is not None:
            index, self._pending_delete = self._pending_delete, None
            service.delete_message(session.id, index)
        if self._pending_retry is not None:
            index, self._pending_retry = self._pending_retry, None
            self._stick_bottom = True
            service.retry_message(session.id, index)

        self._text_selection.finish_frame()
        if target_found:
            self._activity_target_id = ""
            self._stick_bottom = False
            self._last_version = version
        else:
            self._activity_target_id = ""
            self._handle_scroll(version)

    def _sync_height_cache(self, messages, version, signature, theme, font) -> None:
        heights = self._msg_heights
        if (signature != self._hcache_sig or theme is not self._height_theme
                or font is not self._height_font):
            heights.clear()
            self._hcache_sig = signature
            self._height_theme = theme
            self._height_font = font
        if version == self._height_version:
            return
        previous = self._height_messages
        # Preserve only an unchanged prefix. Delete/retry/reorder must not reuse
        # heights by index for different messages. The old streaming tail can
        # finish changing in the same update that appends a new message.
        if len(messages) >= len(previous) and all(
                old is messages[index] for index, old in enumerate(previous)):
            heights.pop(len(previous) - 1, None)
            heights.pop(len(messages) - 1, None)
        else:
            heights.clear()
        self._height_messages = tuple(messages)
        self._height_version = version
        # Deleted/retried messages should not retain media metadata or old
        # mention-label ordinals for the rest of a long-running conversation.
        if hasattr(self, "_execution_cache"):
            identities = {id(message) for message in messages}
            self._execution_cache = {key: value for key, value in self._execution_cache.items() if key in identities}
            self._asset_cache = {key: value for key, value in self._asset_cache.items() if key in identities}
            self._references = {key: value for key, value in self._references.items() if key[1] in identities}
            self._plain_texts = {key: value for key, value in self._plain_texts.items() if key[1] in identities}
            self._static_texts = {key: value for key, value in self._static_texts.items() if key[1] in identities}
            selected = self._text_selection.state.key
            if selected is not None and selected[1] not in identities:
                self._text_selection.clear()

    # ------------------------------------------------------------------
    @classmethod
    def _assistant_continuations_for(cls, messages: tuple[Message, ...] | list[Message]) -> set[int]:
        """Join adjacent speech only when identity, run and handoff agree.

        Tool execution, media, approvals and phase changes retain their own
        header even if the same hero owns both sides of that boundary.
        """
        continued: set[int] = set()
        previous_key = None
        for index, message in enumerate(messages):
            speaker = message.speaker if isinstance(message.speaker, dict) else {}
            role_id, state_id = speaker.get("role_id"), speaker.get("role_state_id")
            eligible = (message.role in {"assistant", "companion"} and role_id and state_id and message.run_id
                        and not is_runtime_speech(message)
                        and message.blocks and all(isinstance(block, TextBlock) for block in message.blocks))
            key = ((message.role, str(role_id), str(state_id), message.run_id,
                    str(speaker.get("recipient_state_id", "")), str(speaker.get("recipient_name", "")),
                    str(speaker.get("collaboration_phase", "")), str(speaker.get("speech_kind", "")))
                   if eligible else None)
            if key is not None and key == previous_key:
                continued.add(index)
            previous_key = key
        return continued

    @staticmethod
    def _message_copy_text(message: Message) -> str:
        parts = [b.text for b in message.blocks if isinstance(b, TextBlock)]
        parts += [b.message for b in message.blocks if isinstance(b, ErrorBlock)]
        return "\n".join(p for p in parts if p).strip()

    @staticmethod
    def _message_copy_all_text(message: Message) -> str:
        """The reply with its thinking, plans, questions, tool summaries and errors, in order."""
        parts: list[str] = []
        for block in message.blocks:
            if isinstance(block, TextBlock) and block.text.strip():
                parts.append(block.text.strip())
            elif isinstance(block, ReasoningBlock) and block.text.strip():
                parts.append(_T("Thought process:") + "\n" + block.text.strip())
            elif isinstance(block, PlanBlock) and (block.title or block.content):
                parts.append("\n".join(text for text in (
                    _T("Plan:") + " " + (block.title.strip() or _T("Untitled plan")), block.content.strip(),
                    _T("Feedback:") + "\n" + block.feedback.strip() if block.feedback.strip() else "") if text))
            elif isinstance(block, QuestionBlock):
                lines = [str(question.get("question") or "").strip() for question in block.questions]
                if any(lines):
                    parts.append("\n".join("? " + line for line in lines if line))
            elif isinstance(block, ToolCallBlock):
                parts.append("› " + render_phrase(tool_card_phrase(block.tool_name, block.arguments, block.result), _T))
            elif isinstance(block, SubagentBlock) and block.task_name:
                parts.append("› " + block.task_name)
            elif isinstance(block, ErrorBlock) and block.message.strip():
                parts.append(_T("Error: ") + block.message.strip())
        return "\n\n".join(parts).strip()

    @staticmethod
    def _has_more_than_reply(message: Message) -> bool:
        return any(isinstance(block, (ReasoningBlock, PlanBlock, QuestionBlock, ToolCallBlock, SubagentBlock))
                   for block in message.blocks)

    @staticmethod
    def _message_action_group_key(message: Message) -> tuple[str, ...]:
        """Return the frozen speaker identity used for adjacent row spacing."""
        speaker = message.speaker if isinstance(message.speaker, dict) else {}
        return (
            str(message.role),
            str(speaker.get("role_id", "")),
            str(speaker.get("role_state_id", "")),
            str(speaker.get("agent_name", "")),
            str(speaker.get("name", "")),
        )

    @classmethod
    def _message_gap_after(cls, message: Message, following: Message | None, *, unit: float) -> float:
        """One total gap after each row, independent of hover or hidden actions."""
        same_speaker = (following is not None and message.role != "user"
                        and cls._message_action_group_key(message) == cls._message_action_group_key(following)
                        and message.run_id == following.run_id)
        return (10.0 if same_speaker or following is None else 18.0) * unit

    @staticmethod
    def _finish_message_spacing(gap: float) -> None:
        """Replace ImGui's trailing item spacing with one intentional row gap."""
        spacing = imgui.get_style().item_spacing
        imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() - spacing[1])
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (spacing[0], 0.0))
        try:
            imgui.dummy((0.0, gap))
        finally:
            imgui.pop_style_var()

    @staticmethod
    def _restore_message_cursor(position: tuple[float, float]) -> None:
        # Cursor ends normally include ItemSpacing beyond the last item. Submit
        # a zero-sized item at that item's bottom rather than extending ImGui's
        # content boundary by positioning alone (which asserts on empty tails).
        imgui.set_cursor_screen_pos((position[0], position[1] - imgui.get_style().item_spacing[1]))
        imgui.dummy((0.0, 0.0))

    @staticmethod
    def _message_action_size(app: "AIStudio") -> tuple[float, float]:
        app.font_manager.push_content_font()
        try:
            unit = max(0.65, imgui.get_font_size() / 20.0)
            return 28.0 * unit, unit
        finally:
            app.font_manager.pop_font()

    @staticmethod
    def _has_message_copy_text(message: Message) -> bool:
        # The action row is drawn every frame; only assemble the potentially
        # long transcript text when the user actually clicks Copy.
        return any(
            (isinstance(block, TextBlock) and bool(block.text.strip()))
            or (isinstance(block, ErrorBlock) and bool(block.message.strip()))
            for block in message.blocks
        )

    def _draw_message_actions(
        self,
        app: "AIStudio",
        index: int,
        message: Message,
        *,
        align_right: bool,
        anchor: tuple[float, float] | None = None,
        body_rect: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> None:
        """Draw one always-visible utility tile in a side slot, never a new row.

        The saved cursor belongs to the message body. The menu owns exactly
        this frozen message even when nearby hero speech shares a header.
        """
        has_copy_text = self._has_message_copy_text(message)
        if not has_copy_text and not self._allow_delete and not (
                message.role != "user" and self._has_more_than_reply(message)):
            if self._action_focus_index == index:
                self._action_focus_index = None
                self._action_focus_message = None
            return
        theme = get_theme()
        restore = tuple(imgui.get_cursor_screen_pos())
        app.font_manager.push_content_font()
        try:
            unit = max(0.65, imgui.get_font_size() / 20.0)
            side = 28.0 * unit
            available = max(1.0, self._layout_width or imgui.get_content_region_avail()[0])
            side = min(side, available)
            origin = anchor if anchor is not None else restore
            # User speech is right aligned; its utility tile sits on the left.
            x = origin[0] if align_right else origin[0] + available - side
            imgui.set_cursor_screen_pos((x, origin[1]))
            rects = self.message_action_rects.setdefault(index, {})
            if body_rect is not None:
                rects["body"] = body_rect
            if scene_button("##msg_act_more", symbol="more", size=(side, side), unit=unit, kind="tile"):
                self._action_focus_index = index
                self._action_focus_message = message
                imgui.open_popup("##MessageActions")
            rects["more"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered():
                draw_text_tooltip(app, _T("Message actions"), anchor=rects["more"])
            imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.control_inner)
            imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
            try:
                if imgui.begin_popup("##MessageActions"):
                    try:
                        # A transcript replacement must not retarget an open
                        # popup just because another message inherited its row.
                        if self._action_focus_message is not message:
                            imgui.close_current_popup()
                        else:
                            width = max(160.0 * unit, *(imgui.calc_text_size(_T(label))[0] + 60 * unit
                                                        for label in ("Retry", "Copy all")))
                            if has_copy_text:
                                if scene_button("##msg_act_copy_menu", _T("Copy"), icon="context_menu/clipboard",
                                                size=(width, 38 * unit), unit=unit,
                                                label_size=imgui.get_font_size() / unit, kind="row"):
                                    self._copy_to_clipboard(app, self._message_copy_text(message))
                                    imgui.close_current_popup()
                                rects["copy"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                                if imgui.is_item_hovered():
                                    request_item_tooltip(_T("Copy the reply"))
                            if message.role != "user" and self._has_more_than_reply(message):
                                if scene_button("##msg_act_copy_all", _T("Copy all"), icon="context_menu/clipboard",
                                                size=(width, 38 * unit), unit=unit,
                                                label_size=imgui.get_font_size() / unit, kind="row"):
                                    self._copy_to_clipboard(app, self._message_copy_all_text(message))
                                    imgui.close_current_popup()
                                rects["copy_all"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                                if imgui.is_item_hovered():
                                    request_item_tooltip(_T("Copy the reply with its thinking, plans and steps"))
                            if message.role == "user":
                                if scene_button("##msg_act_retry", _T("Retry"), icon="context_menu/regenerate",
                                                size=(width, 38 * unit), unit=unit, enabled=self._allow_retry,
                                                label_size=imgui.get_font_size() / unit, kind="row"):
                                    self._pending_retry = index
                                    imgui.close_current_popup()
                                rects["retry"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                            if scene_button("##msg_act_delete", _T("Delete"), icon="common/actions/delete",
                                            size=(width, 38 * unit), unit=unit, enabled=self._allow_delete,
                                            label_size=imgui.get_font_size() / unit, kind="row"):
                                self._pending_delete = index
                                imgui.close_current_popup()
                            rects["delete"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                    finally:
                        imgui.end_popup()
                elif self._action_focus_index == index:
                    self._action_focus_index = None
                    self._action_focus_message = None
            finally:
                imgui.pop_style_color()
                imgui.pop_style_var()
        finally:
            app.font_manager.pop_font()
            self._restore_message_cursor(restore)

    def _draw_message_suggestion_request(self, app: "AIStudio", index: int, message: Message) -> None:
        """Keep the latest reply's primary next-step action below its content."""
        if index != self._suggestion_request_index or not message.blocks:
            return
        app.font_manager.push_content_font()
        try:
            unit = max(0.65, imgui.get_font_size() / 20.0)
            available = max(1.0, self._layout_width or imgui.get_content_region_avail()[0])
            width, show_label = request_slot_width(available, unit=unit)
            suggestions = (getattr(message, "suggestions", None)
                           or getattr(message, "next_steps", None)
                           or getattr(message, "suggested_actions", None))
            rect = draw_suggestion_request(
                app, key=f"{self._session_id}:{index}", state=self._suggestion_state(message, index),
                has_suggestions=bool(suggestions), enabled=self._suggestion_request_enabled,
                size=(width, 32.0 * unit), unit=unit, show_label=show_label,
                on_request=lambda: self._queue_suggestion_request(app, message, index))
            self.suggestion_request_rects[index] = rect
            self.message_action_rects.setdefault(index, {})["request"] = rect
        finally:
            app.font_manager.pop_font()

    @staticmethod
    def _copy_to_clipboard(app: "AIStudio", text: str) -> None:
        bpy.context.window_manager.clipboard = text
        app.push_success_message(_T("Copied to clipboard"))

    # ------------------------------------------------------------------
    def _handle_scroll(self, version: int) -> None:
        if self._usage_scroll_y is not None:
            imgui.set_scroll_y(self._usage_scroll_y)
            self._last_scroll_y = self._usage_scroll_y
            self._usage_scroll_y = None
            self._stick_bottom = False
            self._scroll_restore_pending = False
            self._last_version = version
            return
        io = imgui.get_io()
        max_y = imgui.get_scroll_max_y()
        scroll_y = imgui.get_scroll_y()
        if self._jump_to_latest_pending:
            # A scroll request made after the child contents were submitted can
            # be deferred by ImGui until the next layout. Keep re-applying it
            # until the child reports that it actually reached its current
            # bottom; otherwise the button disappears while the old viewport
            # remains visible.
            self._stick_bottom = True
            imgui.set_scroll_y(_SCROLL_TO_END)
            if max_y <= 4.0 or scroll_y >= max_y - 4.0:
                self._jump_to_latest_pending = False
            self._last_scroll_y = max_y
            self._last_version = version
            return
        if self._text_selection.state.dragging or self._text_selection.state.selected_text:
            self._stick_bottom = False
            self._last_scroll_y = scroll_y
            self._last_version = version
            return
        if self._scroll_restore_pending:
            self._scroll_restore_frames += 1
            target = (
                max_y
                if self._stick_bottom or self._last_scroll_y is None
                else min(max_y, max(0.0, self._last_scroll_y))
            )
            layout_known = self._scroll_restore_frames > 1 or max_y > 4.0
            aligned = max_y <= 4.0 or abs(scroll_y - target) <= 4.0
            if layout_known and aligned:
                self._scroll_restore_pending = False
            else:
                imgui.set_scroll_y(_SCROLL_TO_END if self._stick_bottom else target)
            self._last_scroll_y = target
            self._last_version = version
            return
        window_hovered = imgui.is_window_hovered()
        window_pos = imgui.get_window_pos()
        window_size = imgui.get_window_size()
        scrollbar_w = max(1.0, imgui.get_style().scrollbar_size)
        over_scrollbar = imgui.is_mouse_hovering_rect(
            (window_pos[0] + window_size[0] - scrollbar_w, window_pos[1]),
            (window_pos[0] + window_size[0], window_pos[1] + window_size[1]),
        )
        if (
            not self._scrollbar_drag_active
            and window_hovered
            and over_scrollbar
            and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
        ):
            self._scrollbar_drag_active = True
        elif self._scrollbar_drag_active and not io.mouse_down[0]:
            self._scrollbar_drag_active = False
        scrollbar_dragged_up = (
            self._scrollbar_drag_active
            and self._last_scroll_y is not None
            and scroll_y < self._last_scroll_y
        )
        if (window_hovered and io.mouse_wheel > 0.0) or scrollbar_dragged_up:
            self._stick_bottom = False
        elif (
            not self._stick_bottom
            and scroll_y >= max_y - 4.0
            and not self._jump_press_active
        ):
            self._stick_bottom = True

        if self._stick_bottom:
            if version != self._last_version or scroll_y < max_y:
                imgui.set_scroll_y(max_y)
        else:
            self._draw_jump_to_latest()
        self._last_scroll_y = scroll_y
        self._last_version = version

    def _draw_jump_to_latest(self) -> None:
        """绘制并处理消息区的跳转到底部按钮。"""
        theme = get_theme()
        label = _T("Jump to latest")
        text_size = imgui.calc_text_size(label)
        btn_w = text_size[0] + 28.0
        btn_h = text_size[1] + 12.0
        win_pos = imgui.get_window_pos()
        win_size = imgui.get_window_size()
        pmin = (
            win_pos[0] + (win_size[0] - btn_w) * 0.5,
            win_pos[1] + win_size[1] - btn_h - 12.0 - self.bottom_overlay_offset,
        )
        pmax = (pmin[0] + btn_w, pmin[1] + btn_h)
        io = imgui.get_io()
        hovered = mouse_hovering_rect(pmin, pmax)
        mouse_down = bool(io.mouse_down[0])
        released = bool(imgui.is_mouse_released(imgui.MouseButton.LEFT))
        if hovered and mouse_down:
            self._jump_press_active = True
        elif not mouse_down and not released:
            self._jump_press_active = False
        # This overlay intentionally has no ImGui item.  Consume only the
        # global release edge while the pointer is inside the painted rect:
        # holding the button cannot mutate scroll state or hide the button.
        # Some SlimGUI builds can expose a stale release flag for one frame;
        # an actual click is never valid while the physical button is still
        # down. This hard guard keeps the affordance visible during a hold.
        clicked = hovered and released and not mouse_down
        fill_colors = theme.controls.buttons.primary.fill
        fill = fill_colors.hovered if hovered else fill_colors.normal
        label_colors = theme.controls.buttons.primary.label
        label_color = label_colors.hovered if hovered else label_colors.normal
        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(dl, pmin, pmax, imgui.get_color_u32(fill), btn_h * 0.5, target="controls")
        dl.add_text(
            (pmin[0] + 14.0, pmin[1] + 6.0),
            imgui.get_color_u32(label_color),
            label,
        )
        if clicked:
            self._stick_bottom = True
            self._jump_to_latest_pending = True
            latest_y = imgui.get_scroll_max_y()
            imgui.set_scroll_y(latest_y)
            # Keep the next frame's delta/drag bookkeeping aligned with the
            # explicit jump instead of treating the old position as a user
            # scroll-up on the following frame.
            self._last_scroll_y = latest_y
            self._jump_press_active = False

    def _draw_empty_hint(self, app: "AIStudio") -> None:
        avail = imgui.get_content_region_avail()
        origin = imgui.get_cursor_screen_pos()
        dl = imgui.get_window_draw_list()
        fm = app.font_manager
        cx = origin[0] + avail[0] * 0.5
        wrap_w = max(120.0, avail[0] * 0.86)
        gap = 12.0

        # (文本, 字号, 透明度); 尺寸用对应字号 + 换行宽度测量, 保证两行都居中且可换行
        entries = (
            (_T("Start by describing your idea."), 28, 0.75),
            (_T("Enter to send. Shift+Enter for a new line. Configure models in add-on preferences."), 22, 0.4),
        )
        sizes = []
        for text, px, _alpha in entries:
            imgui.push_font(fm.medium_font, px * fm.font_scale)
            sizes.append(imgui.calc_text_size(text, False, wrap_w))
            imgui.pop_font()

        total_h = sum(s[1] for s in sizes) + gap * (len(entries) - 1)
        y = origin[1] + max(0.0, (avail[1] - total_h) * 0.42)
        for (text, px, alpha), size in zip(entries, sizes):
            dl.add_text(
                fm.medium_font,
                px * fm.font_scale,
                (cx - size[0] * 0.5, y),
                imgui.get_color_u32(chat_visuals()["text" if alpha > .5 else "muted"]),
                text,
                wrap_w,
            )
            y += size[1] + gap
        imgui.dummy((avail[0], avail[1]))

    # ------------------------------------------------------------------
    def _draw_user_message(self, app: "AIStudio", index: int, message: Message) -> None:
        message_start = tuple(imgui.get_cursor_screen_pos())
        assets = self._message_assets(app, self._session_id, message)
        remaining = {id(block) for block in assets}
        ordered = []
        for block in message.blocks:
            if isinstance(block, (ImageBlock, FileBlock)):
                if id(block) not in remaining:
                    continue
                remaining.remove(id(block))
            ordered.append(block)
            if isinstance(block, TextBlock):
                for asset in self._message_assets(app, self._session_id, message, text_uid=block.uid):
                    if id(asset) in remaining:
                        ordered.append(asset)
                        remaining.remove(id(asset))
        groups = _visual_groups(ordered)
        if not groups:
            return
        self._draw_message_header(app, message, user=True)
        last_media = max((i for i, (kind, _) in enumerate(groups) if kind != "block"), default=-1)
        for ordinal, (kind, blocks) in enumerate(groups):
            if kind != "block":
                self._draw_chat_media(app, blocks, message, index, ordinal, assets,
                                      user=True, show_actions=ordinal == last_media)
            elif isinstance(blocks[0], TextBlock):
                self._draw_text_block(app, blocks[0], message=message, index=index, user=True)
        action_end = tuple(imgui.get_cursor_screen_pos())
        avail = self._layout_width or imgui.get_content_region_avail()[0]
        self._draw_message_actions(app, index, message, align_right=True, anchor=message_start,
                                   body_rect=(message_start, (message_start[0] + avail,
                                                             action_end[1] - imgui.get_style().item_spacing[1])))
        self._draw_hero_switch(app, message)
        self._draw_card_result_notice(app, message)

    def _draw_hero_switch(self, app: "AIStudio", message: Message) -> None:
        """One local line when another hero took this message's task, and "Switch hero".

        Neither is model input. Switching sets the chat's hero for its next task;
        a running task keeps its hero.
        """
        service = app.agent_panel.service
        session = service.get_session(self._session_id)
        note = session.hero_switches.get(message.message_id) if session is not None else None
        if not note:
            return
        text = (_T("{hero} handles this one: {current} is working in “{title}”.") if note.get("reason") == "busy"
                else _T("{hero} handles this one: {current} does not do this kind of task."))
        theme = get_theme()
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        imgui.text(wrapped_notice(text.format(hero=note.get("hero", ""), current=note.get("current", ""),
                                              title=note.get("title", ""))))
        imgui.pop_style_color()
        choices = [choice for choice in note.get("choices", ()) if isinstance(choice, dict)
                   and choice.get("state_id") and choice.get("state_id") != session.role_state_id]
        if not choices:
            return
        unit = max(0.65, imgui.get_font_size() / 20.0)
        label = _T("Switch hero")
        popup = "##HeroSwitchMenu:" + message.message_id
        running = service.is_running(self._session_id)
        imgui.begin_disabled(running)
        if scene_button("##hero_switch:" + message.message_id, label,
                        size=(imgui.calc_text_size(label)[0] + 32 * unit, 28 * unit), unit=unit,
                        label_size=imgui.get_font_size() / unit):
            imgui.open_popup(popup)
        imgui.end_disabled()
        if running and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T("You can switch heroes after this task finishes"))
        if not imgui.begin_popup(popup):
            return
        try:
            for choice in choices:
                name = str(choice.get("name") or choice["state_id"])
                if imgui.menu_item(name)[0]:
                    self._switch_hero(app, str(choice.get("role_id", "")), str(choice["state_id"]), name)
        finally:
            imgui.end_popup()

    def _switch_hero(self, app: "AIStudio", role_id: str, state_id: str, name: str) -> None:
        session_id = self._session_id

        def switch(_context: bpy.types.Context) -> None:
            try:
                app.agent_panel.service.activate_role(session_id, role_id, state_id)
            except ValueError as exc:
                logger.warning("Could not switch the chat's hero: %s", exc)
                app.push_error_message(_T("Could not switch the hero"))
                return
            app.push_info_message(_T("{hero} takes your next task in this chat.").format(hero=name))
        app.schedule_action(switch)

    def _draw_card_result_notice(self, app, message):
        workspace = getattr(app, "card_workspace", None)
        if workspace is not None:
            from ...component.card_result_inline import draw_message_results
            draw_message_results(app, workspace, self._session_id, getattr(message, "message_id", ""))

    def _message_references(self, message, index, block):
        raw_text = getattr(block, "reference_text", "")
        if not raw_text:
            return None
        # One projection per TextBlock: two independently wrapped reference
        # paragraphs must not overwrite one another's hit boxes or cache.
        key = (self._session_id, id(message), block.uid)
        view = self._references.get(key)
        if view is None:
            view = self._references[key] = MessageReferencesView()
        return view, raw_text

    def _draw_message_header(self, app, message, *, user=False):
        """Read only the identity frozen when this message was created."""
        snapshot = getattr(message, "speaker", {}) or {}
        if not isinstance(snapshot, dict):
            snapshot = {}
        if snapshot:
            name = display_speaker_name(snapshot, active_locale())
            if not user:
                name = _T(name)
        else:
            name = _T("You" if user else "Agent")
        recipient = str(snapshot.get("recipient_name") or "").strip()
        if recipient and not user:
            name += " · " + _T("To {name}").format(name=recipient)
        fallback_avatar = default_speaker_avatar(snapshot, user=user)
        avatar = str(snapshot.get("avatar") or fallback_avatar)
        start = tuple(imgui.get_cursor_pos())
        origin = tuple(imgui.get_cursor_screen_pos())
        avail = self._layout_width or imgui.get_content_region_avail()[0]
        action_side, action_unit = self._message_action_size(app)
        action_gutter = action_side + 8.0 * action_unit
        with chat_font(app.font_manager):
            side = max(28.0, imgui.get_font_size() * 1.4)
            height = side + 8.0
            avatar_x = origin[0] + avail - side - 3.0 if user else origin[0] + 3.0
            lo, hi = (avatar_x, origin[1] + 2.0), (avatar_x + side, origin[1] + side + 2.0)
            dl = imgui.get_window_draw_list()
            dl.add_image_rounded(speaker_texture(avatar, fallback=fallback_avatar), lo, hi,
                                 (0, 0), (1, 1), 0xFFFFFFFF, side * .5)
            label_lo = (origin[0] + action_gutter if user else hi[0] + 9.0, origin[1])
            label_hi = (lo[0] - 9.0 if user else origin[0] + avail - action_gutter, origin[1] + side + 4.0)
            clipped = draw_ellipsized_text(dl, label_lo, label_hi, name, chat_visuals()["text"],
                                          align=(1.0 if user else 0.0, .5))
            imgui.set_cursor_pos((start[0] + (action_gutter if user else 0.0), start[1]))
            imgui.invisible_button("##message_speaker", (max(1.0, avail - action_gutter), height))
            if clipped and imgui.is_item_hovered():
                request_item_tooltip(name)
            self._restore_message_cursor((origin[0], imgui.get_cursor_screen_pos()[1]))

    def _draw_assistant_header(self, app: "AIStudio", message=None) -> None:
        self._draw_message_header(app, message)

    def _draw_chat_media(self, app, blocks, message, index, ordinal, candidates, *, user=False, show_actions=False):
        start = tuple(imgui.get_cursor_pos())
        avail = self._layout_width or imgui.get_content_region_avail()[0]
        width = max(1.0, avail * .88 - 16.0)
        x = start[0] + (max(0.0, avail - width - 8.0) if user else 8.0)
        imgui.set_cursor_pos((x, start[1]))
        app.font_manager.push_content_font(chat_text_base(get_pref().agent_chat_font_percent))
        try:
            self._media_cards.draw(app, blocks, session_id=self._session_id,
                key=f"{'user' if user else 'result'}:{index}:{ordinal}", width=width,
                appearance="chat_blue" if user else "chat_white",
                selection_group=f"message:{id(message)}", candidates=candidates,
                show_selection_actions=show_actions)
        finally:
            app.font_manager.pop_font()
        end_y = imgui.get_cursor_pos_y()
        imgui.set_cursor_pos((start[0], end_y))
        imgui.dummy((0, 4))

    def _draw_assistant_message(self, app: "AIStudio", session_id: str, index: int, message: Message) -> None:
        if message.blocks and all(isinstance(block, ErrorBlock) and block.uid in self._error_projection
                                  and self._error_projection[block.uid] is None for block in message.blocks):
            return
        if is_runtime_speech(message):
            self._draw_runtime_message(app, message)
            return
        message_start = tuple(imgui.get_cursor_screen_pos())
        if index not in self._message_header_continuations:
            self._draw_assistant_header(app, message)
        all_assets = self._message_assets(app, session_id, message)
        by_id = {b.attachment_id: b for b in all_assets if b.attachment_id}
        by_path = {_asset_path_key(b.path): b for b in all_assets}
        groups = []
        execution_added = False
        for kind, blocks in _visual_groups(message.blocks):
            if kind == "block" and isinstance(blocks[0], (ReasoningBlock, ToolCallBlock, ErrorBlock)):
                if not execution_added:
                    groups.append(("execution", blocks))
                    execution_added = True
                if isinstance(blocks[0], ToolCallBlock):
                    groups.extend(_visual_groups(self._message_assets(app, session_id, message, tool_uid=blocks[0].uid)))
            else:
                groups.append((kind, blocks))
                if kind == "block" and isinstance(blocks[0], TextBlock):
                    groups.extend(_visual_groups(self._message_assets(
                        app, session_id, message, text_uid=blocks[0].uid)))
        seen_ids, seen_paths = set(), set()
        visible_groups = []
        for kind, blocks in groups:
            if kind in {"block", "execution"}:
                visible_groups.append((kind, blocks))
                continue
            visible = []
            for asset in unique_assets(blocks):
                path_key = _asset_path_key(asset.path)
                asset = by_id.get(asset.attachment_id) or by_path.get(path_key) or asset
                path_key = _asset_path_key(asset.path)
                if (asset.attachment_id and asset.attachment_id in seen_ids) or path_key in seen_paths:
                    continue
                seen_ids.add(asset.attachment_id)
                seen_paths.add(path_key)
                visible.append(asset)
            if visible:
                visible_groups.append((kind, visible))
        last_media = max((i for i, (kind, _) in enumerate(visible_groups)
                          if kind not in {"block", "execution"}), default=-1)
        visible_assets = tuple(asset for kind, blocks in visible_groups
                               if kind not in {"block", "execution"} for asset in blocks)
        for ordinal, (kind, blocks) in enumerate(visible_groups):
            if kind not in {"block", "execution"}:
                self._draw_chat_media(app, blocks, message, index, ordinal, visible_assets,
                                      show_actions=ordinal == last_media)
                continue
            block = blocks[0]
            imgui.push_id(block.uid)
            try:
                if kind == "execution":
                    self._draw_execution_summary(app, session_id, message)
                elif isinstance(block, TextBlock):
                    self._draw_text_block(app, block, message=message, index=index)
                elif isinstance(block, QuestionBlock):
                    self._draw_question_summary(app, session_id, block)
                elif isinstance(block, PlanBlock):
                    self._draw_plan_block(app, session_id, block)
                elif isinstance(block, SubagentBlock):
                    self._draw_subagent_block(app, session_id, block)
                elif isinstance(block, ErrorBlock):
                    self._draw_error_block(app, block)
                elif isinstance(block, CheckpointBlock):
                    self._draw_checkpoint_block(app, session_id, block)
                elif isinstance(block, RetryBlock):
                    self._draw_retry_block(app, session_id, block)
            finally:
                imgui.pop_id()
        if not message.blocks and index != self._live_message_index:
            self._draw_stopped_notice()
        if self._usage_ledger is not None:
            summary = self._usage_ledger.summary(message.message_id)
            cached = self._token_usage_views.get(message.message_id)
            if cached is None or cached[0] is not summary or cached[2] != active_locale():
                cached = (summary, usage_view(summary), active_locale())
                self._token_usage_views[message.message_id] = cached
            if draw_usage_row("##ReplyUsage:" + message.message_id, cached[1], self._token_usage_state,
                              fonts=TokenUsageFonts.from_manager(app.font_manager, app.screen_scale)):
                self._msg_heights.pop(index, None)
                key = "##ReplyUsage:" + message.message_id
                if key in self._token_usage_state.expanded:
                    row_top = self._token_usage_state.rects[key][0][1]
                    self._usage_scroll_y = max(0.0, imgui.get_scroll_y() + row_top - imgui.get_window_pos()[1] - 8)
        self._draw_message_suggestions(app, message, index)
        self._draw_message_suggestion_request(app, index, message)
        action_end = tuple(imgui.get_cursor_screen_pos())
        avail = self._layout_width or imgui.get_content_region_avail()[0]
        self._draw_message_actions(app, index, message, align_right=False, anchor=message_start,
                                   body_rect=(message_start, (message_start[0] + avail,
                                                             action_end[1] - imgui.get_style().item_spacing[1])))
        self._draw_card_result_notice(app, message)

    @staticmethod
    def _draw_stopped_notice() -> None:
        """A turn stopped before it produced anything leaves an empty reply; say so."""
        imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.text_muted)
        imgui.text(wrapped_notice(_T("Stopped before replying.")))
        imgui.pop_style_color()
        imgui.dummy((0, 4))

    def _draw_runtime_message(self, app: "AIStudio", message: Message) -> None:
        """Keep saved local status inspectable without impersonating hero speech."""
        app.font_manager.push_content_font(chat_text_base(get_pref().agent_chat_font_percent))
        try:
            if any(isinstance(block, TextBlock) for block in message.blocks):
                if message.speaker.get("speech_purpose") in {"answer", "proposal"}:
                    # Explicit local status questions or preset comparisons
                    # stay readable; automatic host chatter starts collapsed.
                    imgui.set_next_item_open(True, imgui.Cond.ONCE)
                opened, _ = imgui.collapsing_header(_T("System activity") + "##RuntimeMessage:" + message.message_id)
                if opened:
                    for block in message.blocks:
                        if isinstance(block, TextBlock):
                            self._selectable_text(("runtime", block.uid), block.text,
                                                  imgui.get_style_color_vec4(imgui.Col.TEXT))
            # Old squad failures were saved as runtime speech. Keep the primary
            # failure visible even when their historical chatter is collapsed.
            if any(isinstance(block, ErrorBlock) for block in message.blocks):
                self._draw_execution_summary(app, self._session_id, message)
        finally:
            app.font_manager.pop_font()

    def _draw_message_suggestions(self, app: "AIStudio", message: Message, index: int) -> None:
        """Render optional model-provided next steps below the assistant body.

        Discovery and persistence stay outside the renderer.  During rollout the
        host may expose ``suggestions``, ``next_steps`` or ``suggested_actions``
        on a Message; a click is handed to the first registered host callback.
        """
        suggestions = (getattr(message, "suggestions", None)
                       or getattr(message, "next_steps", None)
                       or getattr(message, "suggested_actions", None))
        request_visible = index == self._suggestion_request_index
        if not request_visible:
            return
        callback = (getattr(app, "execute_suggestion", None)
                    or getattr(app, "handle_suggestion", None))
        def execute(item: SuggestionChip):
            if not self._suggestion_execution_enabled:
                return
            service = self._suggestion_request_service
            if service is None or service.conversation_execution_error(self._session_id):
                return
            if callable(callback):
                try:
                    params = inspect.signature(callback).parameters
                except (TypeError, ValueError):
                    params = {}
                context = dict(message=message, index=index, target=item.target,
                               session_id=self._session_id)
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    context = {key: value for key, value in context.items() if key in params}
                try:
                    callback(item.id, **context)
                except Exception as error:
                    from ....logger import logger
                    logger.exception("Suggestion click failed")
                    app.push_error_message(_T(str(error)))
        state = self._suggestion_state(message, index) if request_visible else {}

        # Keep the old choices in place while refreshing; disable their click
        # until the snapshot is replaced so a queued execution cannot race it.
        refreshing = state.get("status") == "loading" or not self._suggestion_execution_enabled
        if refreshing:
            imgui.begin_disabled()
        try:
            draw_suggestion_chips(app, suggestions, key=f"{self._session_id}:{index}",
                                  on_execute=execute, max_items=3)
        finally:
            if refreshing:
                imgui.end_disabled()

    def _suggestion_state(self, message: Message, index: int) -> dict:
        """Share deferred/request state between the chips and the action row."""
        key = (self._session_id, id(message))
        if key in self._suggestion_dispatch_pending:
            return dict(status="loading", error="")
        if key in self._suggestion_dispatch_errors:
            return dict(status="failed", error=self._suggestion_dispatch_errors[key])
        service = self._suggestion_request_service
        return service.suggestion_request_state(self._session_id, index) if service is not None else {}

    def _queue_suggestion_request(self, app, message, index):
        """Freeze the origin and defer all service work until after drawing."""
        session_id = self._session_id
        service = app.agent_panel.service
        if service.conversation_execution_error(session_id):
            return
        owner_valid = capture_guard()
        key = (session_id, id(message))
        if key in self._suggestion_dispatch_pending:
            return
        self._suggestion_dispatch_pending.add(key)
        self._suggestion_dispatch_errors.pop(key, None)

        def request(_context):
            try:
                panel = app.agent_panel
                session = panel.service.get_session(session_id)
                if (app.is_closed() or app.should_exit() or session is None or not owner_valid()
                        or panel.service.conversation_execution_error(session_id)):
                    return
                with session.transcript.lock:
                    messages = session.transcript.messages
                    if index != latest_request_index(messages, kind=session.kind) or messages[index] is not message:
                        return
                # This uses the frozen session, even if a different chat is
                # now visible. The service revalidates before publishing.
                panel.request_suggestions(session_id, index)
            except Exception:
                from ....logger import logger
                logger.exception("Cannot request next-step suggestions")
                self._suggestion_dispatch_errors[key] = "Cannot get suggestions right now"
            finally:
                self._suggestion_dispatch_pending.discard(key)
        try:
            app.schedule_action(request)
        except Exception:
            from ....logger import logger
            logger.exception("Cannot queue next-step suggestion request")
            self._suggestion_dispatch_pending.discard(key)
            self._suggestion_dispatch_errors[key] = "Cannot get suggestions right now"

    def _message_assets(self, app, session_id, message, *, tool_only=False, tool_uid=None, text_uid=None):
        key = id(message)
        version = getattr(self, "_render_version", -1)
        cached = self._asset_cache.get(key)
        if cached is not None and cached[0] == version:
            if text_uid is not None:
                return cached[4].get(text_uid, ())
            if tool_uid is not None:
                return cached[3].get(tool_uid, ())
            return cached[2 if tool_only else 1]
        assets = []
        by_tool = {}
        records = None
        for block in message.blocks:
            if not isinstance(block, ToolCallBlock):
                continue
            asset_start = len(assets)
            for item in getattr(block, "output_assets", ()) or ():
                if not isinstance(item, dict) or item.get("status", "available") != "available" or not item.get("path"):
                    continue
                common = dict(path=str(item["path"]), name=str(item.get("name") or Path(item["path"]).name),
                              attachment_id=str(item.get("attachment_id") or ""),
                              source_locations=item.get("source_locations") or [],
                              local_reference=item.get("local_reference") or {})
                if item.get("type") == "image":
                    assets.append(ImageBlock(**common))
                else:
                    assets.append(FileBlock(**common, preview_path=str(item.get("preview_path") or ""),
                                            source_asset_id=str(item.get("source_asset_id") or "")))
            if block.image_paths:
                if records is None:
                    session = app.agent_panel.service.get_session(session_id)
                    records = {item.path: item for item in session.attachments.values()} if session else {}
                for path in block.image_paths:
                    record = records.get(path)
                    assets.append(ImageBlock(path=path, name=Path(path).name,
                        attachment_id=record.id if record else f"tool:{block.uid}:{path}",
                        source_locations=record.source_locations if record else [],
                        local_reference=record.local_reference if record else {}))
            by_tool[block.uid] = unique_assets(assets[asset_start:])
        # Structured tool metadata is authoritative (especially preview/source
        # identity); legacy explicit blocks remain a compatible fallback.
        tool_assets = unique_assets(assets)
        assets.extend(b for b in message.blocks if isinstance(b, (ImageBlock, FileBlock)))
        # Explicit attachments retain their position and authoritative metadata.
        # A text link must not move an existing result above its tool/attachment.
        occupied = {_asset_path_key(asset.path) for asset in assets}
        by_text = {}
        session_records = None
        for block in message.blocks:
            if not isinstance(block, TextBlock):
                continue
            linked = []
            for asset in self._linked_assets.get(block.text):
                path_key = _asset_path_key(asset.path)
                if path_key in occupied:
                    continue
                if session_records is None:
                    session = app.agent_panel.service.get_session(session_id)
                    session_records = {_asset_path_key(item.path): item
                                       for item in session.attachments.values()} if session else {}
                record = session_records.get(path_key)
                if record is not None:
                    cls = ImageBlock if isinstance(asset, ImageBlock) else FileBlock
                    values = {name: getattr(record, name) for name in cls.__dataclass_fields__
                              if name not in {"uid", "kind", "attachment_id"} and hasattr(record, name)}
                    values["attachment_id"] = record.id
                    asset = cls(**values)
                linked.append(asset)
                occupied.add(path_key)
            by_text[block.uid] = tuple(linked)
            assets.extend(linked)
        result = unique_assets(assets)
        self._asset_cache[key] = (version, result, tool_assets, by_tool, by_text)
        if text_uid is not None:
            return by_text.get(text_uid, ())
        if tool_uid is not None:
            return by_tool.get(tool_uid, ())
        return tool_assets if tool_only else result

    def _draw_execution_summary(self, app, session_id, message):
        key = id(message)
        version = getattr(self, "_render_version", -1)
        cached = self._execution_cache.get(key)
        if cached is None or cached[0] != version:
            steps = execution_steps(message.blocks)
            title = steps_phrase(str(step.latest.tool_name) for step in steps
                                 if step.latest.kind == "tool_call")
            self._execution_cache[key] = (version, steps, title)
        else:
            steps, title = cached[1], cached[2]
        if not steps:
            return
        uid = -steps[0].blocks[0].uid
        expanded = self._is_expanded(session_id, uid)
        clicked, pmin, pmax, hovered, visible = self._collapsible_header("##execution", expanded)
        if clicked:
            self._toggle(session_id, uid)
            expanded = not expanded
        terminal_error = (self._render_run_error if message.run_id and message.run_id == self._render_run_id else "")
        waiting = message.blocks[-1] if message.blocks and isinstance(message.blocks[-1], RetryBlock) else None
        status = execution_status(steps, terminal_error=terminal_error,
                                  paused=any(isinstance(block, CheckpointBlock) for block in message.blocks),
                                  retry="" if waiting is None else "paused" if waiting.paused else "backoff")
        if visible:
            theme = get_theme()
            dl = imgui.get_window_draw_list()
            draw_smooth_rect_filled(dl, pmin, pmax,
                imgui.get_color_u32(theme.palette.bg_base),
                theme.radius.control_inner, target="surfaces")
            active = status in {task_status.WORKING, "Thinking…", task_status.GENERATING, "Preparing assets",
                                task_status.QUEUED, task_status.RETRYING}
            if active:
                self._draw_spinner(dl, (pmin[0] + 24.0, (pmin[1] + pmax[1]) * 0.5))
            else:
                color = theme.palette.danger if status == task_status.FAILED else chat_visuals(theme)["accent"]
                dl.add_circle_filled((pmin[0] + 24.0, (pmin[1] + pmax[1]) * 0.5), 4, imgui.get_color_u32(color), 16)
            # Say what the calls did ("Interface · Read ×2"); reasoning-only steps keep the old title.
            heading = render_phrase(title, _T) if title is not None else _T("Execution summary") + f" · {len(steps)}"
            self._draw_header_labels(app, pmin, pmax, heading, task_state_text(status), hovered)
        for step in steps:
            latest = step.latest
            failure = ((isinstance(latest, ToolCallBlock) and tool_phase(latest) == "failed")
                       or isinstance(latest, ErrorBlock))
            if not expanded and not failure:
                if isinstance(latest, ToolCallBlock):
                    # A finished guide or demo stays one click away while its steps are folded.
                    self._draw_guide_replay(app, session_id, latest)
                    self._draw_demo_replay(app, session_id, latest)
                continue
            imgui.push_id(latest.uid)
            try:
                if len(step.blocks) > 1:
                    poll_uid = -latest.uid
                    polls_open = self._is_expanded(session_id, poll_uid)
                    clicked, lo, hi, over, shown = self._collapsible_header("##queries", polls_open)
                    if clicked:
                        self._toggle(session_id, poll_uid)
                        polls_open = not polls_open
                    if shown:
                        self._draw_header_labels(app, lo, hi,
                            _T("Task progress") + f" · {len(step.blocks)}", task_state_text(tool_phase_label(latest)), over, leading=20)
                    if polls_open:
                        for query in step.blocks:
                            imgui.push_id(query.uid)
                            try:
                                self._draw_tool_block(app, session_id, query)
                            finally:
                                imgui.pop_id()
                elif isinstance(latest, ReasoningBlock):
                    self._draw_reasoning_block(app, session_id, latest)
                elif isinstance(latest, ErrorBlock):
                    self._draw_error_block(app, latest)
                else:
                    self._draw_tool_block(app, session_id, latest)
            finally:
                imgui.pop_id()
        imgui.dummy((0, 4))

    @staticmethod
    def _draw_header_labels(app, pmin, pmax, title, status, hovered, *, leading=36.0):
        dl = imgui.get_window_draw_list()
        columns = header_columns(pmin, pmax, imgui.calc_text_size(status)[0], leading=leading)
        visuals = chat_visuals()
        title_cut = draw_ellipsized_text(dl, *columns[0], title, visuals["text"] if hovered else visuals["muted"])
        status_cut = draw_ellipsized_text(dl, *columns[1], status, visuals["muted"], align=(1.0, 0.5))
        if hovered and (title_cut or status_cut):
            draw_text_tooltip(app, title, (status,), anchor=(pmin, pmax), hover_delay_ms=300,
                              hover_key=f"conversation-title:{imgui.get_id('##title')}")

    def _draw_text_block(self, app: "AIStudio", block: TextBlock, *, message=None, index=0, user=False) -> None:
        text = block.text
        # Sent Markdown links use the same labels and click handling as replies;
        # ordinary user prose keeps its existing compact plain-text layout.
        plain_user = user and "](" not in text
        markdown = self._user_chat_markdown if user else self._chat_markdown
        references = self._message_references(message, index, block) if message is not None else None
        if not text and references is None:
            return
        start = tuple(imgui.get_cursor_pos())
        avail = self._layout_width or imgui.get_content_region_avail()[0]
        action_side, action_unit = self._message_action_size(app)
        action_gutter = action_side + 8.0 * action_unit if index in self._message_header_continuations else 0.0
        body_avail = max(1.0, avail - action_gutter)
        max_width = max(1.0, min(max(60.0, avail * .88 - 16.0 - _BUBBLE_PAD * 2),
                               body_avail - 16.0 - _BUBBLE_PAD * 2))
        selection_key = (self._session_id, id(message), block.uid)
        workspace = getattr(app, "card_workspace", None)
        if workspace is not None and message is not None:
            from ...cards.conversation_sources import freeze_conversation_selection, references_from_document
            self._text_selection.bind_source(selection_key,
                lambda document, span: freeze_conversation_selection(self._session_id, message, block,
                    document, span, references_from_document(document, references[0] if references else None)),
                workspace.enqueue_conversation_selection)
        with chat_font(app.font_manager):
            width = max_width
            if references is not None:
                view, raw_text = references
                width, height = view.prepare_compact(raw_text, unique_assets(b for b in message.blocks
                    if isinstance(b, (ImageBlock, FileBlock))), width)
            elif plain_user:
                view = self._plain_texts.get(selection_key)
                if view is None:
                    view = self._plain_texts[selection_key] = MessageReferencesView()
                width, height = view.prepare_compact(text, (), width)
            else:
                # Preserve the existing CJK punctuation allowance for prose;
                # rich text now fits its actual painted bounds as well.
                if not any(mark in text for mark in ("#", "*", "`", "[", "|")):
                    ideal = markdown.plain_width(app, text)
                    # A short sentence may use the spare side margin to keep
                    # its final CJK punctuation on the same line.
                    hard_max = max(1.0, body_avail - 16.0 - _BUBBLE_PAD * 2)
                    width = min(hard_max, max(60.0, ideal if ideal <= hard_max else width))
                else:
                    width = markdown.compact_width(app, text, width)
                height = markdown.measure(app, text, width)
            bubble_w, bubble_h = width + _BUBBLE_PAD * 2, height + _BUBBLE_PAD * 2
            x = start[0] + (max(0.0, avail - bubble_w - 8.0) if user else 8.0)
            imgui.set_cursor_pos((x, start[1]))
            origin = tuple(imgui.get_cursor_screen_pos())
            draw_chat_bubble(imgui.get_window_draw_list(), origin,
                             (origin[0] + bubble_w, origin[1] + bubble_h), user=user)
            imgui.set_cursor_pos((x + _BUBBLE_PAD, start[1] + _BUBBLE_PAD))
            if references is not None:
                view.draw(app, key=f"{index}:{block.uid}",
                          source_list_id=f"genesis-history:{self._session_id}:{index}",
                          on_hover=self._media_cards.draw_hover,
                          text_color=chat_visuals()["user_body" if user else "body"], user=user,
                          selection_controller=self._text_selection, selection_key=selection_key)
            elif plain_user:
                view.draw(app, key=f"{index}:{block.uid}", text_color=chat_visuals()["user_body"], user=True,
                          selection_controller=self._text_selection, selection_key=selection_key)
            else:
                markdown.draw(app, text, width, selection_controller=self._text_selection,
                                         selection_key=selection_key)
            imgui.set_cursor_pos((start[0], start[1] + bubble_h))
            # Register the bubble extent once. Inter-message spacing belongs to
            # the list, so hidden actions cannot leave a second trailing gap.
            imgui.dummy((0, 0))
            if workspace is not None and self._text_selection.state.key == selection_key:
                selected = self._text_selection.snapshot()
                if selected is not None:
                    register = getattr(workspace, "register_text_selection", None)
                    if register:
                        register(selected["origin"], selected["text"], selected["selection"],
                                 (origin, (origin[0] + bubble_w, origin[1] + bubble_h)))
                    self._text_selection.draw_actions(app, selection_key, min(avail, bubble_w))

    def _draw_error_block(self, app: AIStudio, block: ErrorBlock) -> None:
        details = (self._error_projection[block.uid] if block.uid in self._error_projection
                   else terminal_error_details(block))
        if details is None:
            return
        theme = get_theme()
        text = _T(block.message_id).format(**block.message_values) if block.message_id else block.message
        self._selectable_text(("error", block.uid), _T("Error: ") + text, theme.palette.danger)
        if quota_exhausted_error(block):
            self._draw_quota_exchange_button(app)
        limited = output_limit_model(block)
        if limited is not None:
            self._draw_output_limit_button(app, block.uid, *limited)
        if details:
            opened, _ = imgui.collapsing_header(_T("Details") + f" · {len(details)}##error-details:{block.uid}")
            if opened:
                color = imgui.get_style_color_vec4(imgui.Col.TEXT)
                for ordinal, detail in enumerate(details):
                    self._selectable_text(("error-detail", block.uid, ordinal), detail, color)
        imgui.dummy((0, 4))

    @staticmethod
    def _draw_quota_exchange_button(app: AIStudio) -> None:
        """Shortcut from a balance refusal to the Account Center's Genesis CP exchange."""
        unit = max(0.65, imgui.get_font_size() / 20.0)
        label = _T("Exchange Genesis CP")
        width = imgui.calc_text_size(label)[0] + 32 * unit
        if scene_button("##quota_exchange", label, size=(width, 30 * unit), unit=unit,
                        label_size=imgui.get_font_size() / unit, primary=True):
            def open_exchange(_context: bpy.types.Context) -> None:
                app.settings_panel.open_unified("account")
            app.schedule_action(open_exchange)

    @staticmethod
    def _draw_output_limit_button(app: AIStudio, uid: int, provider: str, model_id: str) -> None:
        """Shortcut from a truncated reply to its model's output limit, for models the user configures."""
        if provider == OFFICIAL_PROVIDER_NAME or not any(
                option.provider == provider and option.model_id == model_id
                for option in app.agent_panel.service.config.list_all_models()):
            return  # Official models and removed ones have no limit the user can set.
        unit = max(0.65, imgui.get_font_size() / 20.0)
        label = _T("Set Output Limit")
        width = imgui.calc_text_size(label)[0] + 32 * unit
        if scene_button(f"##output_limit:{uid}", label, size=(width, 30 * unit), unit=unit,
                        label_size=imgui.get_font_size() / unit, primary=True):
            def open_model(_context: bpy.types.Context) -> None:
                bpy.ops.bas.edit_agent_model("INVOKE_DEFAULT", provider_name=provider, original_model_id=model_id,
                                             focus_output_limit=True)
            app.schedule_action(open_model)
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Thinking counts toward the output limit. Raise this model's limit, "
                                    "or lower its reasoning."))

    @staticmethod
    def _draw_checkpoint_block(app: AIStudio, session_id: str, block: CheckpointBlock) -> None:
        """A neutral pause notice. Continue is offered only for the latest, idle run."""
        theme = get_theme()
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        imgui.text(wrapped_notice(checkpoint_notice(block)))
        imgui.pop_style_color()
        service = app.agent_panel.service
        session = service.get_session(session_id)
        if (session is not None and session.paused_round_checkpoint() is block
                and not service.is_running(session_id) and not session.has_pending_interaction()):
            unit = max(0.65, imgui.get_font_size() / 20.0)
            # Fixing the blocker continues the task by itself; the shortcut leads there.
            fix = {("balance", True): (_T("Exchange Genesis CP"), "account"),
                   ("auth", True): (_T("Sign In"), "account"),
                   ("auth", False): (_T("Models & Services"), "generation")}.get(
                (block.reason, block.provider == OFFICIAL_PROVIDER_NAME))
            if block.reason == "token_limit":
                fix = (_T("Change limit"), "agent")
            if fix is not None:
                fix_label, category = fix
                width = imgui.calc_text_size(fix_label)[0] + 32 * unit
                if scene_button("##checkpoint_fix", fix_label, size=(width, 30 * unit), unit=unit,
                                label_size=imgui.get_font_size() / unit, primary=True):
                    def open_fix(_context: bpy.types.Context) -> None:
                        app.settings_panel.open_unified(category)
                    app.schedule_action(open_fix)
                imgui.same_line()
            label = _T("Continue task")
            width = imgui.calc_text_size(label)[0] + 32 * unit
            if scene_button("##checkpoint_continue", label, size=(width, 30 * unit), unit=unit,
                            label_size=imgui.get_font_size() / unit, primary=True):
                def resume(_context: bpy.types.Context) -> None:
                    service.continue_after_checkpoint(session_id, label)
                app.schedule_action(resume)
        imgui.dummy((0, 4))

    def _draw_retry_block(self, app: AIStudio, session_id: str, block: RetryBlock) -> None:
        """Neutral spinner and the wait before the next attempt; the failure text only lives in the tooltip.

        A paused round also offers "Retry now", which ends its wait at once.
        """
        theme = get_theme()
        origin = imgui.get_cursor_screen_pos()
        line_h = imgui.get_text_line_height()
        self._draw_spinner(
            imgui.get_window_draw_list(),
            (origin[0] + 8.0, origin[1] + line_h * 0.5),
        )
        imgui.set_cursor_screen_pos((origin[0] + 22.0, origin[1]))
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        imgui.text(wrapped_notice(retry_notice(block, time.time())))
        imgui.pop_style_color()
        if block.reason and imgui.is_item_hovered():
            request_item_tooltip(block.reason)
        service = app.agent_panel.service
        if block.paused and service.is_running(session_id):
            unit = max(0.65, imgui.get_font_size() / 20.0)
            label = _T("Retry now")
            width = imgui.calc_text_size(label)[0] + 32 * unit
            if scene_button("##retry_now", label, size=(width, 30 * unit), unit=unit,
                            label_size=imgui.get_font_size() / unit, primary=True):
                def retry(_context: bpy.types.Context) -> None:
                    service.retry_now(session_id)
                app.schedule_action(retry)
        imgui.dummy((0, 4))

    def _draw_question_summary(
        self,
        app: "AIStudio",
        session_id: str,
        block: QuestionBlock,
    ) -> None:
        """Keep only a compact result summary in the conversation history.

        A run that continued with the recommended answers lists them and offers
        the other options of each single-choice question; picking one tells the
        model (see AgentService.change_assumed_answer).
        """

        theme = get_theme()
        if block.status == "waiting":
            title = task_state_text(task_status.WAITING_FOR_YOU)
        elif block.status == "assumed":
            title = _T("Continued with the recommended answers. Pick another option to change one.")
        elif block.status == "error":
            title = task_state_text(task_status.FAILED)
        elif block.status == "answered":
            title = _T("User answered")
        elif block.status == "skipped":
            title = _T("Questions skipped")
        else:
            title = _T("Question canceled")
        self._selectable_text(("question", block.uid), title, theme.palette.text_muted)
        if block.status in {"answered", "assumed"}:
            for answer in block.answers:
                question_id = str(answer.get("question_id") or "")
                # Preserve the original membership semantics (option ids are
                # compared as strings against the answer payload values).
                selected_option_ids = set(answer.get("selected_option_ids", []))
                question = next(
                    (
                        item
                        for item in block.questions
                        if str(item.get("id") or "") == question_id
                    ),
                    {},
                )
                options = [option for option in question.get("options", []) if isinstance(option, dict)]
                labels = [
                    split_recommended_label(option.get("label"))[0]
                    for option in options
                    if str(option.get("id") or "")
                    in selected_option_ids
                ]
                custom = str(answer.get("custom") or "").strip()
                values = [*labels, *([custom] if custom else [])]
                if not values:
                    continue
                prompt = str(question.get("question") or question_id).strip()
                changed = block.status == "assumed" and any(
                    str(option.get("id") or "") in selected_option_ids and not option.get("recommended")
                    for option in options)
                self._selectable_text(
                    ("answer", block.uid, question_id),
                    _T("· ") + prompt + _T(" → ") + ", ".join(values) + (_T(" (changed)") if changed else ""),
                    imgui.get_style_color_vec4(imgui.Col.TEXT))
                if block.status == "assumed" and not question.get("multiple"):
                    self._draw_answer_choices(app, session_id, block, question_id, prompt,
                                              [option for option in options
                                               if str(option.get("id") or "") not in selected_option_ids])
        imgui.dummy((0, 6.0))

    @staticmethod
    def _draw_answer_choices(app: "AIStudio", session_id: str, block: QuestionBlock, question_id: str,
                             prompt: str, options: list[dict]) -> None:
        """The other options of an assumed answer; a click sends the change."""
        chips = [SuggestionChip(str(option.get("id") or ""), split_recommended_label(option.get("label"))[0],
                                str(option.get("description") or ""), category="conversation")
                 for option in options]
        clicked = draw_suggestion_chips(app, chips, key=f"{session_id}:{block.uid}:{question_id}",
                                        max_items=len(chips))
        chosen = next((chip for chip in chips if chip.id == clicked), None)
        if chosen is None:
            return
        text = _T("For “{question}”, use {answer} instead.").format(question=prompt, answer=chosen.label)

        def change(_context: bpy.types.Context) -> None:
            if not app.agent_panel.service.change_assumed_answer(
                    session_id, block.call_id, question_id, chosen.id, text):
                app.push_error_message(_T("Could not change the answer"))
        app.schedule_action(change)

    def _draw_plan_block(
        self,
        app: "AIStudio",
        session_id: str,
        block: PlanBlock,
    ) -> None:
        """History plan card: waiting = stub (交互卡片钉在 composer 上方)."""

        theme = get_theme()
        if block.status == "waiting":
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text(_T("Plan awaiting review"))
            imgui.pop_style_color()
            imgui.dummy((0, 6.0))
            return

        expanded = self._is_expanded(session_id, block.uid)
        clicked, pmin, pmax, hovered, visible = self._collapsible_header("##plan", expanded, trailing=True)
        if clicked:
            self._toggle(session_id, block.uid)

        if visible:
            dl = imgui.get_window_draw_list()
            draw_smooth_rect_filled(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32(chat_visuals(theme)["hover" if hovered else "bubble"]),
                theme.radius.control_inner,
                target="surfaces",
            )
            cy = (pmin[1] + pmax[1]) * 0.5
            if block.status == "approved":
                color = _status_color("success")
            elif block.status == "rejected":
                color = chat_visuals(theme)["accent"]
            elif block.status == "error":
                color = theme.palette.danger
            else:
                color = _status_color("cancelled")
            dl.add_circle_filled((pmin[0] + 24.0, cy), 4.0, imgui.get_color_u32(color), 16)

            status_text = task_state_text(_PLAN_STATUS_LABELS.get(block.status, block.status))
            title = block.title.strip() or _T("Untitled plan")
            self._draw_header_labels(app, pmin, pmax, f"{_T('Plan:')} {title}", status_text, hovered)
            self._header_copy(app, "##plan_copy", pmin, pmax, "\n\n".join(text for text in (
                f"{_T('Plan:')} {title}", block.content.strip(),
                _T("Feedback:") + "\n" + block.feedback.strip() if block.feedback.strip() else "") if text))

        if expanded:
            if block.content:
                self._draw_indented_markdown(app, block.content, part=("plan", block.uid))
            if block.status == "rejected" and block.feedback:
                self._draw_indented_muted_text(
                    _T("Feedback:") + "\n" + block.feedback, part=("plan-feedback", block.uid)
                )
            if block.saved_path:
                self._draw_indented_muted_text(
                    _T("Saved to:") + " " + block.saved_path, part=("plan-path", block.uid)
                )
        imgui.dummy((0, 2))

    # ------------------------------------------------------------------
    def _is_expanded(self, session_id: str, uid: int) -> bool:
        return self._expanded.get((session_id, uid), False)

    def _toggle(self, session_id: str, uid: int) -> None:
        key = (session_id, uid)
        self._expanded[key] = not self._expanded.get(key, False)
        if self._drawing_message_index is None:
            self._msg_heights.clear()
        else:
            self._msg_heights.pop(self._drawing_message_index, None)

    def _collapsible_header(self, ident: str, expanded: bool, *,
                            trailing: bool = False) -> tuple[bool, tuple, tuple, bool, bool]:
        """占位 + 命中。返回 (clicked, pmin, pmax, hovered, visible)。

        visible=False 时箭头不画, 调用方也应跳过自己的装饰绘制。
        ``trailing`` 在右端留出一个方形位置给 ``_header_copy``。
        """
        avail = imgui.get_content_region_avail()[0]
        header_h = max(_HEADER_H, imgui.get_text_line_height() + 16.0)
        width = avail - (header_h if trailing else 0.0)
        clicked = imgui.invisible_button(ident, (max(1.0, width), header_h))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        visible = imgui.is_item_visible()
        if not visible:
            return clicked, pmin, pmax, False, False
        hovered = imgui.is_item_hovered()
        dl = imgui.get_window_draw_list()
        # 展开箭头
        col = imgui.get_color_u32(chat_visuals()["text" if hovered else "muted"])
        cx = pmin[0] + 8.0
        cy = (pmin[1] + pmax[1]) * 0.5
        if expanded:
            dl.add_triangle_filled((cx - 5, cy - 3), (cx + 5, cy - 3), (cx, cy + 4), col)
        else:
            dl.add_triangle_filled((cx - 3, cy - 5), (cx - 3, cy + 5), (cx + 4, cy), col)
        return clicked, pmin, pmax, hovered, visible

    def _skill_named(self, phrase):
        """A skill card names the skill as people see it ("Scene health check"), not its identifier."""
        names = getattr(self, "skill_display_names", None)
        args = dict(phrase.args)
        if not names or "skill" not in args or args["skill"] not in names:
            return phrase
        # The names are already in the user's language (the panel translates them).
        return type(phrase)(phrase.msgid, tuple((key, names[args["skill"]] if key == "skill" else value)
                                                for key, value in phrase.args), phrase.localized,
                            phrase.literal, phrase.prefix, phrase.suffix)

    def _header_copy(self, app: "AIStudio", ident: str, pmin, pmax, text: str) -> None:
        """A copy tile in the square ``_collapsible_header(trailing=True)`` left free.

        Shown while the header row is hovered; copies the card's whole text,
        folded or not.
        """
        side = pmax[1] - pmin[1]
        if not text or not mouse_hovering_rect(pmin, (pmax[0] + side, pmax[1])):
            return
        after = tuple(imgui.get_cursor_screen_pos())
        unit = max(.65, imgui.get_font_size() / 20.)
        tile = min(side - 4.0, 28.0 * unit)
        imgui.set_cursor_screen_pos((pmax[0] + (side - tile) * .5, pmin[1] + (side - tile) * .5))
        if scene_button(ident, icon="context_menu/clipboard", size=(tile, tile), unit=unit, kind="tile"):
            self._copy_to_clipboard(app, text)
        self.message_action_rects.setdefault("header_copy", {})[ident] = (
            tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Copy"))
        imgui.set_cursor_screen_pos(after)

    def _draw_reasoning_block(self, app: "AIStudio", session_id: str, block: ReasoningBlock) -> None:
        expanded = self._is_expanded(session_id, block.uid)
        clicked, pmin, pmax, hovered, visible = self._collapsible_header("##reasoning", expanded, trailing=True)
        if clicked:
            self._toggle(session_id, block.uid)

        if visible:
            if block.running:
                label = _T("Thinking…")
            else:
                label = _T("Thought for")
            dl = imgui.get_window_draw_list()
            self._draw_header_labels(app, pmin, pmax, label, f"{block.duration:.0f}s", hovered,
                                     leading=36.0 if block.running else 20.0)
            if block.running:
                self._draw_spinner(dl, (pmin[0] + 24.0, (pmin[1] + pmax[1]) * 0.5))
            self._header_copy(app, "##reasoning_copy", pmin, pmax, block.text.strip())

        if expanded and block.text:
            self._draw_indented_muted_text(block.text, part=("reasoning", block.uid))

    def _draw_tool_block(self, app: "AIStudio", session_id: str, block: ToolCallBlock) -> None:
        expanded = self._is_expanded(session_id, block.uid)
        clicked, pmin, pmax, hovered, visible = self._collapsible_header("##tool", expanded)
        if clicked:
            self._toggle(session_id, block.uid)

        # todo_write 卡片特化: 标题显示进度, 展开区渲染 checklist(解析失败回退通用渲染)
        # Defer parsing until the header is visible or the body is expanded;
        # clipped collapsed cards do not need their JSON decoded this frame.
        todos = None
        if block.tool_name == _TODO_WRITE_TOOL and (visible or expanded):
            todos = self._cached_todo_result(block)

        if visible:
            theme = get_theme()
            dl = imgui.get_window_draw_list()
            # 卡片底色
            draw_smooth_rect_filled(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32(chat_visuals(theme)["hover" if hovered else "bubble"]),
                theme.radius.control_inner,
                target="surfaces",
            )

            # 状态点
            cy = (pmin[1] + pmax[1]) * 0.5
            dot_center = (pmin[0] + 24.0, cy)
            phase = tool_phase(block)
            if phase in {"running", "generating", "downloading"}:
                pulse = 0.55 + 0.45 * math.sin(time.time() * 5.0)
                color = (*chat_visuals(theme)["accent"][:3], pulse)
            elif phase == "failed":
                color = theme.palette.danger
            else:
                color = _status_color(block.status)
            dl.add_circle_filled(dot_center, 4.0, imgui.get_color_u32(color), 16)

            status_text = task_state_text(tool_phase_label(block))
            if todos is not None:
                total = len(todos)
                completed = sum(1 for t in todos if t.get("status") == "completed")
                label = f"{_T('Tasks updated:')} {completed}/{total}"
            else:
                label = render_phrase(self._skill_named(tool_card_phrase(block.tool_name, block.arguments, block.result)),
                                      _T)
            self._draw_header_labels(app, pmin, pmax, label, status_text, hovered)
        self._draw_guide_replay(app, session_id, block)
        self._draw_demo_replay(app, session_id, block)

        if expanded:
            if todos is not None:
                self._draw_todo_checklist(todos)
            else:
                parts = []
                if block.arguments:
                    parts.append(_T("Arguments:") + "\n" + block.arguments)
                if block.result:
                    parts.append(_T("Result:") + "\n" + block.result)
                if parts:
                    self._draw_selectable_tool_details("\n\n".join(parts))
        imgui.dummy((0, 2))

    def _draw_guide_replay(self, app: "AIStudio", session_id: str, block: ToolCallBlock) -> None:
        """A finished ``point_to``: show its guide again from the first step.

        A guide the user went through step by step adds "You followed it through".
        """
        if block.tool_name != POINT_TO_TOOL or block.status != "success":
            return
        steps = self._guide_steps(block)
        if not steps:
            return
        session = app.agent_panel.service.get_session(session_id)
        followed = bool(session is not None and session.guide_outcomes.get(block.call_id, {}).get("completed"))
        unit = max(0.65, imgui.get_font_size() / 20.0)
        label = _T("Show me again", GUIDE_TCTX)
        width = imgui.calc_text_size(label)[0] + 32 * unit
        imgui.dummy((0, 2 * unit))
        if scene_button(f"##guide_replay:{block.uid}", label, size=(width, 30 * unit), unit=unit,
                        label_size=imgui.get_font_size() / unit, kind="tile"):
            PRESENCE.show_guide(session_id, tuple(replace(step, source=block.call_id) for step in steps), join=False)
        self.guide_replay_rects[block.uid] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        imgui.same_line()
        # "3 steps · Render Engine → Outliner"; a one-step guide is its target's name.
        count = _T("{count} steps", GUIDE_TCTX).format(count=len(steps)) if len(steps) > 1 else ""
        summary = " · ".join(part for part in (count, " → ".join(_guide_step_name(step) for step in steps)) if part)
        done = "✓ " + _T("You followed it through", GUIDE_TCTX) if followed else ""
        room = imgui.get_content_region_avail()[0] - (imgui.calc_text_size(done)[0] + 12 * unit if done else 0.)
        if imgui.calc_text_size(summary)[0] > room:
            summary = count
        if summary and imgui.calc_text_size(summary)[0] > room:
            summary = ""
        imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + (30 * unit - imgui.get_text_line_height()) * .5)
        palette = get_theme().palette
        if summary:
            imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
            try:
                imgui.text(summary)
            finally:
                imgui.pop_style_color()
        if done:
            if summary:
                imgui.same_line(0, 12 * unit)
            imgui.push_style_color(imgui.Col.TEXT, palette.success)
            try:
                imgui.text(done)
            finally:
                imgui.pop_style_color()
            self.guide_followed_rects[block.uid] = (tuple(imgui.get_item_rect_min()),
                                                    tuple(imgui.get_item_rect_max()))

    def _draw_demo_replay(self, app: "AIStudio", session_id: str, block: ToolCallBlock) -> None:
        """A finished ``demonstrate``: watch it again or try its steps, while they are still the newest undo steps.

        Either one undoes the demo first; a demo the user tried through adds "You followed it through".
        """
        if block.tool_name != DEMONSTRATE_TOOL or block.status not in {"success", "error"}:
            return
        cached = self._demo_cache.get(block.uid)
        if cached is None or cached[0] is not block.arguments:
            parsed = parse_demo(block.arguments)
            cached = (block.arguments, () if isinstance(parsed, str) else parsed)
            self._demo_cache[block.uid] = cached
            if len(self._demo_cache) > 64:
                self._demo_cache.pop(next(iter(self._demo_cache)))
        if not cached[1]:
            return
        title, steps = cached[1]
        presence = app.__dict__.get("agent_presence")
        player = presence.demo if presence is not None else None
        ready = player is not None and player.can_take_back(block.call_id)
        session = app.agent_panel.service.get_session(session_id)
        followed = bool(session is not None
                        and session.guide_outcomes.get(TRY_SOURCE + block.call_id, {}).get("completed"))
        unit = max(0.65, imgui.get_font_size() / 20.0)
        size = imgui.get_font_size() / unit
        imgui.dummy((0, 2 * unit))
        for key, label, try_it in (("again", _T("Watch again", GUIDE_TCTX), False),
                                   ("try", _T("Try it yourself", GUIDE_TCTX), True)):
            width = imgui.calc_text_size(label)[0] + 32 * unit
            if scene_button(f"##demo_{key}:{block.uid}", label, size=(width, 30 * unit), unit=unit, label_size=size,
                            kind="tile", primary=try_it, enabled=ready) and player is not None:
                player.take_back(block.call_id, try_it=try_it)
            self.demo_replay_rects[f"{key}:{block.uid}"] = (tuple(imgui.get_item_rect_min()),
                                                            tuple(imgui.get_item_rect_max()))
            if not ready and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T("Other changes came after it; use Ctrl+Z to step back", GUIDE_TCTX))
            imgui.same_line(0, 8 * unit)
        summary = " · ".join(part for part in (_T("Demo", GUIDE_TCTX), _T("{count} steps", GUIDE_TCTX).format(
            count=len(steps)), title) if part)
        done = "✓ " + _T("You followed it through", GUIDE_TCTX) if followed else ""
        room = imgui.get_content_region_avail()[0] - (imgui.calc_text_size(done)[0] + 12 * unit if done else 0.)
        if imgui.calc_text_size(summary)[0] > room:
            summary = ""
        imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + (30 * unit - imgui.get_text_line_height()) * .5)
        palette = get_theme().palette
        imgui.push_style_color(imgui.Col.TEXT, palette.text_muted)
        try:
            imgui.text(summary)
        finally:
            imgui.pop_style_color()
        if done:
            imgui.same_line(0, 12 * unit)
            imgui.push_style_color(imgui.Col.TEXT, palette.success)
            try:
                imgui.text(done)
            finally:
                imgui.pop_style_color()

    @staticmethod
    def _parse_todo_result(block: ToolCallBlock) -> list[dict] | None:
        """从 todo_write 成功结果中解析清单; 任何异常都回退到通用渲染。"""
        if block.status != "success" or not block.result:
            return None
        # 结果 JSON 单行输出, 其后可能追加 "warning:" / "Reminder:" 等提示行
        payload_text = block.result.splitlines()[0]
        try:
            payload = json.loads(payload_text)
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        todos = payload.get("todos")
        if not isinstance(todos, list):
            return None
        return [item for item in todos if isinstance(item, dict)]

    def _guide_steps(self, block: ToolCallBlock) -> tuple[GuideStep, ...]:
        """A finished point_to's steps; scrolling does not decode its arguments again."""
        cached = self._guide_cache.get(block.uid)
        if cached is not None and cached[0] is block.arguments:
            return cached[1]
        steps = parse_steps(block.arguments)
        steps = () if isinstance(steps, str) else steps
        self._guide_cache[block.uid] = (block.arguments, steps)
        if len(self._guide_cache) > 256:
            self._guide_cache.pop(next(iter(self._guide_cache)))
        return steps

    def _cached_todo_result(self, block: ToolCallBlock) -> list[dict] | None:
        cached = self._todo_cache.get(block.uid)
        if cached is not None:
            cached_status, cached_result, parsed = cached
            if cached_status == block.status and cached_result is block.result:
                return parsed
        parsed = self._parse_todo_result(block)
        self._todo_cache[block.uid] = (block.status, block.result, parsed)
        # Keep the view cache bounded when a long-running session accumulates
        # many tool calls.  Eviction only affects future parsing work.
        if len(self._todo_cache) > 256:
            self._todo_cache.pop(next(iter(self._todo_cache)))
        return parsed

    def _draw_todo_checklist(self, todos: list[dict]) -> None:
        theme = get_theme()
        imgui.indent(_EXPANDED_PAD_X)
        for item in todos:
            status = str(item.get("status", "pending"))
            glyph = _TODO_GLYPHS.get(status, "○")
            if status == "completed":
                color = _status_color("success")
            elif status == "in_progress":
                color = chat_visuals(theme)["accent"]
            elif status == "cancelled":
                color = theme.palette.text_muted
            else:
                color = chat_visuals(theme)["text"]
            self._selectable_text(("todo", str(item.get("id", "")), item.get("content", "")),
                                  f"{glyph} {item.get('content', '')}", color)
        imgui.unindent(_EXPANDED_PAD_X)
        imgui.dummy((0, 4))

    def _draw_subagent_block(
        self,
        app: "AIStudio",
        session_id: str,
        block: SubagentBlock,
    ) -> None:
        from ..runtime.service import AgentService

        service = AgentService.get_instance()
        child = service.get_session(block.agent_id)
        status = child.run_status if child is not None else block.status
        started_at = (
            child.started_at if child is not None and child.started_at else block.started_at
        )
        finished_at = (
            child.finished_at if child is not None else block.finished_at
        )
        end = finished_at or time.time()
        duration = max(0.0, end - started_at) if started_at else 0.0

        theme = get_theme()
        expanded = self._is_expanded(session_id, block.uid)
        clicked, pmin, pmax, hovered, visible = self._collapsible_header(
            "##subagent",
            expanded,
        )
        if clicked:
            self._toggle(session_id, block.uid)

        status_text = task_state_text(task_status.RUN_STATES.get(status, status))
        if visible:
            dl = imgui.get_window_draw_list()
            draw_smooth_rect_filled(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32(chat_visuals(theme)["hover" if hovered else "bubble"]),
                theme.radius.control_inner,
                target="surfaces",
            )
            cy = (pmin[1] + pmax[1]) * 0.5
            if status == "running":
                pulse = 0.55 + 0.45 * math.sin(time.time() * 5.0)
                color = (*chat_visuals(theme)["accent"][:3], pulse)
            elif status == "completed":
                color = _status_color("success")
            elif status == "error":
                color = theme.palette.danger
            else:
                color = _status_color(status)
            dl.add_circle_filled(
                (pmin[0] + 24.0, cy),
                4.0,
                imgui.get_color_u32(color),
                16,
            )

            task_name = (
                child.task_name if child is not None else block.task_name
            ) or _T("Subagent")
            self._draw_header_labels(app, pmin, pmax, task_name,
                                     f"{status_text} · {duration:.0f}s", hovered)

        if expanded:
            if child is None:
                details = _T("Subagent session is unavailable.") + f"\nID: {block.agent_id}"
            else:
                prompt = self._subagent_initial_prompt(child)
                try:
                    definition = service.config.resolve_agent_definition(
                        child.agent_name,
                        require_enabled=False,
                    )
                    agent_display_name = _T(definition.name)
                except ValueError:
                    agent_display_name = child.agent_name
                details_parts = [
                    f"{_T('Agent ID:')} {child.id}",
                    f"{_T('Agent:')} {agent_display_name}",
                    f"{_T('Model:')} {child.model_key}",
                    f"{_T('Status:')} {status_text}",
                ]
                if prompt:
                    details_parts.append(_T("Task:") + "\n" + _truncate(prompt, 1200))
                if child.run_error:
                    details_parts.append(
                        _T("Error:") + "\n" + _truncate(child.run_error, 1200)
                    )
                details = "\n\n".join(details_parts)
            self._draw_indented_muted_text(details, part=("subagent", block.uid))
            if child is not None and child.final_result:
                self._draw_indented_markdown(app, _truncate(child.final_result, 4000), part=("subagent-result", block.uid))

            if child is not None:
                if status == "running":
                    if CustomWidgets.small_button(_T("Stop") + "##subagent_stop"):
                        service.stop(child.id)
                    imgui.same_line()

                is_open = (
                    self._is_subagent_open(child.id)
                    if self._is_subagent_open is not None
                    else False
                )
                selected_scope = push_button_selected() if is_open else None
                open_label = (
                    _T("Conversation open")
                    if is_open
                    else _T("Open conversation")
                )
                open_clicked = CustomWidgets.small_button(
                    open_label + "##subagent_open"
                )
                if selected_scope is not None:
                    selected_scope.pop()
                if open_clicked and self._inspect_subagent is not None:
                    self._inspect_subagent(child.id)

                descendants = self._flatten_subagents(service, child.id)
                if descendants:
                    lines = [_T("Descendants:")]
                    for descendant, depth in descendants:
                        descendant_status = descendant.run_status
                        indent = "  " * depth
                        lines.append(
                            f"{indent}↳ {descendant.task_name or descendant.display_title}"
                            f" · {descendant_status}"
                        )
                    self._draw_indented_muted_text("\n".join(lines))
        imgui.dummy((0, 2))

    @staticmethod
    def _subagent_initial_prompt(session: "Session") -> str:
        with session.transcript.lock:
            for message in session.transcript.messages:
                if message.role == "user":
                    return "\n".join(
                        block.text
                        for block in message.blocks
                        if isinstance(block, TextBlock)
                    ).strip()
        return ""

    @staticmethod
    def _flatten_subagents(service, parent_id: str) -> list[tuple["Session", int]]:
        flattened: list[tuple["Session", int]] = []
        pending = [(child, 1) for child in service.get_children(parent_id)]
        seen: set[str] = set()
        while pending:
            child, depth = pending.pop(0)
            if child.id in seen:
                continue
            seen.add(child.id)
            flattened.append((child, depth))
            pending.extend(
                (grandchild, depth + 1)
                for grandchild in service.get_children(child.id)
            )
        return flattened

    @staticmethod
    def _draw_image_hover_preview(app: "AIStudio", path: str, tex_id) -> None:
        """与历史面板图像卡片一致的弹出式大图预览。"""
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.card)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12, 12))
        imgui.begin_tooltip()
        tex = TexturePool.get_tex(tex_id)
        file_name = Path(path).stem
        if tex and tex.width and tex.height:
            imgui.text(f"{file_name} [{tex.width}x{tex.height}]")
            imgui.dummy((0, 0))
            canvas_tex_width = app.screen_scale * tex.width
            canvas_tex_height = app.screen_scale * tex.height
            canvas_width = app.screen_width * 0.7
            canvas_height = app.screen_height * 0.7
            if canvas_tex_width > canvas_width:
                canvas_tex_scale = canvas_width / canvas_tex_width
                canvas_tex_height *= canvas_tex_scale
                canvas_tex_width *= canvas_tex_scale
            if canvas_tex_height > canvas_height:
                canvas_tex_scale = canvas_height / canvas_tex_height
                canvas_tex_height *= canvas_tex_scale
                canvas_tex_width *= canvas_tex_scale
            aw = imgui.get_content_region_avail()[0]
            if canvas_tex_width < aw:
                canvas_tex_scale = aw / canvas_tex_width
                canvas_tex_height *= canvas_tex_scale
                canvas_tex_width *= canvas_tex_scale
            imgui.invisible_button("##AgentImageHoverPreview", (canvas_tex_width, canvas_tex_height))
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            imgui.get_window_draw_list().add_image_rounded(
                tex_id, pmin, pmax, (0, 0), (1, 1), 0xFFFFFFFF, theme.radius.card * 0.8
            )
        else:
            imgui.text(file_name)
        imgui.end_tooltip()
        imgui.pop_style_var(2)

    @staticmethod
    def _video_thumb_tex_id(path: str) -> int:
        fallback = TexturePool.get_tex_id(_VIDEO_FALLBACK_ICON)
        return VideoThumbnailCache.get_tex_id(path, fallback)

    @staticmethod
    def _video_hover_title(path: str) -> str:
        if path not in _MP4_INFO_CACHE:
            try:
                _MP4_INFO_CACHE[path] = get_mp4_info(path)
            except Exception:
                _MP4_INFO_CACHE[path] = None
        info = _MP4_INFO_CACHE[path]
        parts: list[str] = []
        if info:
            if info.width > 0 and info.height > 0:
                parts.append(info.resolution)
            if info.duration > 0:
                parts.append(f"{info.duration:.2f}s")
        suffix = f" [{' · '.join(parts)}]" if parts else ""
        return f"{Path(path).stem}{suffix}"

    @staticmethod
    def _draw_video_hover_preview(app: "AIStudio", path: str, thumb_tex_id) -> None:
        """与多媒体资产输入一致: hover 播放预览。"""
        app.video_preview.mark_hovered(path)
        icon = app.video_preview.get_tex_id(path, thumb_tex_id)
        tex = TexturePool.get_tex(icon)
        title = MessageListView._video_hover_title(path)
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.card)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12, 12))
        imgui.begin_tooltip()
        imgui.text(title)
        if tex is None or not tex.width or not tex.height:
            imgui.dummy((0, imgui.get_style().frame_padding[1]))
            imgui.image(icon, (72.0, 72.0))
            imgui.end_tooltip()
            imgui.pop_style_var(2)
            return
        imgui.dummy((0, 0))
        preview_w, preview_h = calc_video_hover_preview_size(
            tex.width,
            tex.height,
            max_width=app.screen_width,
            max_height=app.screen_height,
            factor=0.8,
        )
        imgui.invisible_button("##AgentVideoHoverPreview", (preview_w, preview_h))
        pmin = imgui.get_item_rect_min()
        pmax = imgui.get_item_rect_max()
        imgui.get_window_draw_list().add_image_rounded(
            icon, pmin, pmax, (0, 0), (1, 1), 0xFFFFFFFF, theme.radius.card * 0.8
        )
        imgui.end_tooltip()
        imgui.pop_style_var(2)

    @classmethod
    def _draw_video_strip(cls, app: "AIStudio", paths: list[str], *, align_right: bool, size: float, attachment_blocks=()) -> None:
        paths = [path for path in paths if path][:6]
        blocks = {block.path: block for block in attachment_blocks}
        if not paths:
            return
        gap = 6.0
        rounding = 12.0
        if align_right:
            total_w = size * len(paths) + gap * (len(paths) - 1)
            avail = imgui.get_content_region_avail()[0]
            imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, avail - total_w))

        dl = imgui.get_window_draw_list()
        for index, path in enumerate(paths):
            if index:
                imgui.same_line(0.0, gap)
            imgui.invisible_button(f"##message_video_{index}_{path}", (size, size))
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            hovered = imgui.is_item_hovered()
            block = blocks.get(path)
            if block is not None:
                payload = transcript_attachment_payload(block)
                if payload is not None:
                    asset_drag_source(app, payload)
            if Path(path).is_file():
                tex_id = TexturePool.get_tex_id(block.preview_path) if block and block.preview_path else cls._video_thumb_tex_id(path)
                tex = TexturePool.get_tex(tex_id)
                if tex and tex.width and tex.height:
                    fbw = tex.width / max(tex.width, tex.height)
                    fbh = tex.height / max(tex.width, tex.height)
                    CustomWidgets.draw_fitted_image(dl, tex_id, pmin, pmax, fbw, fbh, rounding)
                else:
                    draw_smooth_rect_filled(dl, pmin, pmax, imgui.get_color_u32(chat_visuals()["media"]), rounding, target="controls")
                CustomWidgets.draw_cell_border(dl, pmin, pmax, hovered)
                if hovered:
                    cls._draw_video_hover_preview(app, path, tex_id)
            else:
                draw_smooth_rect_filled(dl, pmin, pmax, imgui.get_color_u32(chat_visuals()["media"]), rounding, target="controls")
                CustomWidgets.draw_cell_border(dl, pmin, pmax, hovered)
                if hovered:
                    request_item_tooltip(Path(path).name)

    @classmethod
    def _draw_file_strip(cls, app: "AIStudio", files: list[FileBlock], *, align_right: bool) -> None:
        files = [block for block in files if block.path]
        if not files:
            return
        gap = 6.0
        chip_h = 28.0
        chip_pad_x = 10.0
        labels = []
        widths = []
        for block in files:
            label = block.name or Path(block.path).name
            if Path(block.path).suffix.lower() == ".basgroup":
                label = f"{_T('Resource group')} · {label}"
            elif is_reference_model(block.path):
                label = f"{_T('Model')} · {label}"
            text_w = imgui.calc_text_size(label)[0]
            labels.append(label)
            widths.append(text_w + chip_pad_x * 2)
        if align_right:
            total_w = sum(widths) + gap * (len(files) - 1)
            avail = imgui.get_content_region_avail()[0]
            imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, avail - total_w))

        theme = get_theme()
        dl = imgui.get_window_draw_list()
        for index, (block, label, width) in enumerate(zip(files, labels, widths)):
            if index:
                imgui.same_line(0.0, gap)
            imgui.invisible_button(f"##message_file_{index}_{block.path}", (width, chip_h))
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            hovered = imgui.is_item_hovered()
            payload = transcript_attachment_payload(block)
            if payload is not None:
                asset_drag_source(app, payload)
            draw_smooth_rect_filled(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32(chat_visuals(theme)["media"]),
                theme.radius.control_inner,
                target="controls",
            )
            CustomWidgets.draw_cell_border(dl, pmin, pmax, hovered)
            text_size = imgui.calc_text_size(label)
            dl.add_text(
                (
                    pmin[0] + chip_pad_x,
                    pmin[1] + max(0.0, (chip_h - text_size[1]) * 0.5),
                ),
                imgui.get_color_u32(chat_visuals(theme)["text"]),
                label,
            )
            if hovered:
                details = [block.name or Path(block.path).name]
                if Path(block.path).suffix.lower() == ".basgroup":
                    details.append(_T("Resource group"))
                elif is_reference_model(block.path):
                    details.append(f"{_T('Model')} · {Path(block.path).suffix.lstrip('.').upper()}")
                if block.source_object:
                    details.append(_T("Scene snapshot: {name}").format(name=block.source_object))
                elif block.source_asset_id:
                    details.append(_T("From asset library"))
                details.append(block.path)
                media_spec = MEDIA_FORMATS.get(block.path)
                visual = block.preview_path or (
                    block.path
                    if media_spec is not None and media_spec.media_type == MediaType.IMAGE
                    else ""
                )
                if visual:
                    tex_id = TexturePool.get_tex_id(visual)
                    tex = TexturePool.get_tex(tex_id)
                    if tex and tex.width and tex.height:
                        cls._draw_image_hover_preview(app, visual, tex_id)
                        continue
                request_item_tooltip("\n".join(details))

    @classmethod
    def _draw_image_strip(cls, app: "AIStudio", paths: list[str], *, align_right: bool, size: float, attachment_blocks=()) -> None:
        paths = [path for path in paths if path][:3]
        blocks = {block.path: block for block in attachment_blocks}
        if not paths:
            return
        gap = 6.0
        rounding = 12.0
        if align_right:
            total_w = size * len(paths) + gap * (len(paths) - 1)
            avail = imgui.get_content_region_avail()[0]
            imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + max(0.0, avail - total_w))

        dl = imgui.get_window_draw_list()
        for index, path in enumerate(paths):
            if index:
                imgui.same_line(0.0, gap)
            imgui.invisible_button(f"##message_image_{index}_{path}", (size, size))
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            hovered = imgui.is_item_hovered()
            block = blocks.get(path)
            if block is not None:
                payload = transcript_attachment_payload(block)
                if payload is not None:
                    asset_drag_source(app, payload)
            if Path(path).is_file():
                tex_id = TexturePool.get_tex_id(path)
                tex = TexturePool.get_tex(tex_id)
                if tex and tex.width and tex.height:
                    fbw = tex.width / max(tex.width, tex.height)
                    fbh = tex.height / max(tex.width, tex.height)
                    CustomWidgets.draw_fitted_image(dl, tex_id, pmin, pmax, fbw, fbh, rounding)
                    CustomWidgets.draw_cell_border(dl, pmin, pmax, hovered)
                    if hovered:
                        cls._draw_image_hover_preview(app, path, tex_id)
                else:
                    draw_smooth_rect_filled(
                        dl,
                        pmin,
                        pmax,
                        imgui.get_color_u32(chat_visuals()["media"]),
                        rounding,
                        target="controls",
                    )
                    CustomWidgets.draw_cell_border(dl, pmin, pmax, hovered)
                    if hovered:
                        request_item_tooltip(Path(path).name)
            else:
                draw_smooth_rect_filled(
                    dl,
                    pmin,
                    pmax,
                    imgui.get_color_u32(chat_visuals()["media"]),
                    rounding,
                    target="controls",
                )
                CustomWidgets.draw_cell_border(dl, pmin, pmax, hovered)
                missing = _T("Missing image")
                text_size = imgui.calc_text_size(missing)
                dl.add_text(
                    (pmin[0] + (size - text_size[0]) * 0.5, pmin[1] + (size - text_size[1]) * 0.5),
                    imgui.get_color_u32(chat_visuals()["muted"]),
                    missing,
                )

    def _draw_indented_markdown(self, app: "AIStudio", text: str, part: object = None) -> None:
        """展开区 markdown 面板: bg_base 圆角底 + markdown 内容(subagent 结果等)。"""
        theme = get_theme()
        avail = imgui.get_content_region_avail()[0]
        wrap_w = max(40.0, avail - _EXPANDED_PAD_X * 2)
        panel_h = self._markdown.measure(app, text, wrap_w) + _EXPANDED_PAD_Y * 2
        origin = imgui.get_cursor_screen_pos()
        draw_smooth_rect_filled(
            imgui.get_window_draw_list(),
            origin,
            (origin[0] + avail, origin[1] + panel_h),
            imgui.get_color_u32(theme.palette.bg_base),
            theme.radius.control_inner,
            target="surfaces",
        )
        cursor = imgui.get_cursor_pos()
        imgui.set_cursor_pos((cursor[0] + _EXPANDED_PAD_X, cursor[1] + _EXPANDED_PAD_Y))
        key = (self._session_id, id(self._drawing_message), "static",
               ("markdown", part if part is not None else hash(text)))
        self._markdown.draw(app, text, wrap_width=wrap_w, selection_controller=self._text_selection,
                            selection_key=key)
        imgui.set_cursor_pos((cursor[0], cursor[1] + panel_h))
        imgui.dummy((0, 4))

    def _selectable_text(self, part: object, text: str, color, *, width: float | None = None) -> None:
        """Wrapped read-only text that can be selected and copied like a reply.

        ``part`` tells apart several texts of one block (for example an
        error's message and each of its details).
        """
        if not text:
            return
        message = self._drawing_message
        key = (self._session_id, id(message), "static", part)
        view = self._static_texts.get(key)
        if view is None:
            view = self._static_texts[key] = SelectablePlainText()
        wrap = max(1.0, float(width) if width is not None else imgui.get_content_region_avail()[0])
        view.draw(text, wrap, color, selection_controller=self._text_selection, selection_key=key)

    def _draw_indented_muted_text(self, text: str, part: object = None) -> None:
        """展开区正文: bg_base 圆角底 + muted 文字, 可选中复制。"""
        theme = get_theme()
        avail = imgui.get_content_region_avail()[0]
        origin = imgui.get_cursor_screen_pos()
        wrap_w = max(40.0, avail - _EXPANDED_PAD_X * 2)
        key = (self._session_id, id(self._drawing_message), "static",
               ("muted", part if part is not None else hash(text)))
        view = self._static_texts.get(key)
        if view is None:
            view = self._static_texts[key] = SelectablePlainText()
        panel_h = view.prepare(text, wrap_w) + _EXPANDED_PAD_Y * 2

        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(
            dl,
            origin,
            (origin[0] + avail, origin[1] + panel_h),
            imgui.get_color_u32(theme.palette.bg_base),
            theme.radius.control_inner,
            target="surfaces",
        )

        cursor = imgui.get_cursor_pos()
        imgui.set_cursor_pos((cursor[0] + _EXPANDED_PAD_X, cursor[1] + _EXPANDED_PAD_Y))
        self._selectable_text(("muted", part if part is not None else hash(text)), text,
                              theme.palette.text_muted, width=wrap_w)

        imgui.set_cursor_pos((cursor[0], cursor[1] + panel_h))
        imgui.dummy((0, 4))

    @staticmethod
    def _draw_selectable_tool_details(text: str) -> None:
        """只读工具详情，支持鼠标选择参数和返回文本。"""
        theme = get_theme()
        avail = imgui.get_content_region_avail()[0]
        wrap_w = max(40.0, avail - _EXPANDED_PAD_X * 2)
        # The native editor keeps the complete text; measuring a short prefix
        # is enough to choose its bounded viewport, even for very large results.
        text_size = imgui.calc_text_size(text[:2400], False, wrap_w)
        panel_h = min(text_size[1] + _EXPANDED_PAD_Y * 2, max(160.0, imgui.get_text_line_height() * 14))

        scope = push_text_input()
        imgui.push_style_var(
            imgui.StyleVar.FRAME_PADDING,
            (_EXPANDED_PAD_X, _EXPANDED_PAD_Y),
        )
        imgui.push_style_var(
            imgui.StyleVar.FRAME_ROUNDING,
            theme.radius.control_inner,
        )
        imgui.push_style_color(imgui.Col.FRAME_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
        try:
            imgui.input_text_multiline(
                "##tool_details",
                text,
                (-1.0, panel_h),
                imgui.InputTextFlags.READ_ONLY | imgui.InputTextFlags.WORD_WRAP,
            )
        finally:
            imgui.pop_style_color(4)
            imgui.pop_style_var(2)
            scope.pop()
        imgui.dummy((0, 4))

    @staticmethod
    def _draw_spinner(dl, center: tuple[float, float]) -> None:
        t = imgui.get_time()
        radius = 6.0
        start_angle = t * 6.0
        dl.path_clear()
        dl.path_arc_to(center, radius, start_angle, start_angle + math.pi * 1.4, 24)
        dl.path_stroke(imgui.get_color_u32(chat_visuals()["accent"]), 0, 2.0)
