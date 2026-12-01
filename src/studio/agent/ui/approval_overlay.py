"""Agent 权限审批弹层与"权限&自动托管"设置区块(imgui, 面板族风格)。

弹层由 AIStudio.handler_draw 每帧调用, 与当前激活面板无关; 待审请求来自
ApprovalCenter(生成 / 附件传输 / 编码 / 工作区绑定), 多个请求按提交顺序
排队逐个处理。与 Blender 内置对话框不同, 点击面板其他位置或切换会话不会
误拒请求, 请求超时/取消后卡片自动消失。
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from ..attachments import AttachmentTransferDetails
from ..coding_approval import CodingApprovalDetails
from ..visibility.actions import control_card_phrase, render
from ..visibility.presence import ControlTarget
from ...gui.agent_marks import action_color
from ...gui.texture import TexturePool
from ..markdown import MarkdownView
from ..memory import SCOPE_PROJECT, SCOPE_USER
from ..memory.tools import MemoryProposalDetails
from ..workspace_bind import WorkspaceBindDetails
from ...approvals import (
    APPROVAL_KIND_ATTACHMENT,
    APPROVAL_KIND_CODING,
    APPROVAL_KIND_GENERATION,
    APPROVAL_KIND_MEMORY,
    APPROVAL_KIND_WORKSPACE_BIND,
    SCOPE_ALWAYS,
    SCOPE_ONCE,
    SCOPE_SESSION,
    ApprovalCenter,
    ApprovalTicketView,
)
from ...generation.approval import (
    AssetBatchApprovalDetails,
    GenerationApprovalDetails,
    GenerationApprovalManager,
    MediaGenerationApprovalDetails,
)
from ...gui.app.themes import get_theme
from ...gui.app.themes.const import _WHITE
from ...gui.app.themes.scheme import state
from ...gui.controls import (
    EnumTile,
    EnumTileStyle,
    IconButton,
    enum_tile_style,
    icon_button_style,
)
from ...gui.components.setting_rows import (
    RowMetrics, SettingRows, hover_card, info_mark, push_detail_font, row_button, row_button_width, row_toggle,
    toggle_width,
)
from ...gui.dialog import DialogAction, ModalDialog
from ...gui.dialog_layout import DETAIL_WIDTH
from ...gui.paint import draw_ellipsized_text
from ...gui.widgets import CustomWidgets, mouse_hovering_rect
from ...ops import FileCallbackRegistry
from ...permissions import EXTERNAL_SESSION_ID, GenerationBudgetPolicy
from ....i18n import PROP_TCTX, _T
from ....logger import logger

if TYPE_CHECKING:
    from ..memory import MemoryEntry
    from ..runtime.service import AgentService
    from ..sessions import Session
    from ...panels.app import AIStudio

_APPROVAL_MODAL_ID = "##AgentApprovalModal"
_MAX_ASSET_ROWS = 4
_PROMPT_PREVIEW_CHARS = 240
_ASSET_DESCRIPTION_CHARS = 120

_SCOPE_HINTS = {
    SCOPE_ONCE: "Only this request will be allowed.",
    SCOPE_SESSION: (
        "Matching requests up to this cost are allowed for this Agent session."
    ),
    SCOPE_ALWAYS: (
        "A matching rule up to this cost is saved in permissions.json."
    ),
}
_CODING_SCOPE_HINTS = {
    SCOPE_ONCE: "Only this request will be allowed.",
    SCOPE_SESSION: (
        "Actions of this type are auto-approved for this Agent session."
    ),
}
_SCOPE_LABELS = (
    (SCOPE_ONCE, "Allow Once"),
    (SCOPE_SESSION, "This Session"),
    (SCOPE_ALWAYS, "Always Allow"),
)
_ACTION_LABELS = {
    "generation.image": "Image generation",
    "generation.video": "Video generation",
    "generation.model": "3D model generation",
    "generation.assets": "Generated 3D objects",
}
_CODING_ACTION_LABELS = {
    "file.write": "Write file",
    "file.edit": "Edit file",
    "shell.run": "Run shell command",
    "python.run": "Run Python in Blender",
    "addon.reload": "Reload add-on",
    "blender.inspect": "Inspect Blender scene",
    "blender.navigate": "Change Blender view or selection",
    "blender.render": "Render in Blender",
    "blender.scene.edit": "Edit Blender scene",
    "network.search": "Search the web",
    "network.fetch": "Fetch web content",
    "mcp.call": "Call MCP tool",
    "mcp.destructive": "Call destructive MCP tool",
    "computer.observe": "Look at the screen",
    "computer.control": "Operate the computer",
}
_CODING_ACTION_WARNINGS = {
    "file.write": "This action writes a file in the bound workspace.",
    "file.edit": "This action modifies a file in the bound workspace.",
    "shell.run": "This action runs a shell command in the bound workspace.",
    "python.run": (
        "This action executes Python code in the running Blender."
    ),
    "addon.reload": (
        "This action reloads a Blender add-on in the running Blender."
    ),
    "blender.inspect": (
        "This action reads scene data or captures a screenshot from the "
        "running Blender."
    ),
    "blender.navigate": (
        "This action changes the active workspace, selection, mode, or "
        "viewport in the running Blender."
    ),
    "blender.render": (
        "This action starts a render job in the running Blender and writes "
        "an image file."
    ),
    "blender.scene.edit": (
        "This action applies the displayed structured changes to the running "
        "Blender scene as one undoable operation."
    ),
    "network.search": (
        "This action sends the displayed query to the selected external "
        "search Provider."
    ),
    "network.fetch": (
        "This action retrieves public web content from the displayed sources."
    ),
    "mcp.call": "This action calls a tool on an external MCP server.",
    "computer.observe": "This action captures the screen or a window, including what other apps show.",
    "mcp.destructive": (
        "This MCP tool declares itself destructive; its effects may be "
        "irreversible."
    ),
}
_JSON_DETAIL_ACTIONS = frozenset(
    {
        "mcp.call",
        "mcp.destructive",
        "blender.inspect",
        "blender.navigate",
        "blender.render",
        "blender.scene.edit",
    }
)
_CODE_PREVIEW_CHARS = 6000
# Card geometry in design pixels (``ModalDialog.px``).
_CODE_PANEL_MAX_H = 220.0
_CODE_PANEL_INSET = 6.0
_PREVIEW_MAX_H = 220.0
_TEXT_MIN_W = 40.0
_EFFECT_LABELS = {
    "allow": "Allow",
    "ask": "Ask",
    "deny": "Deny",
}


def _muted_wrapped(text: str) -> None:
    theme = get_theme()
    imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def _warning_wrapped(text: str) -> None:
    theme = get_theme()
    imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
    imgui.text_wrapped(text)
    imgui.pop_style_color()


def draw_config_section_title(app: "AIStudio", title: str, *, info: str = "", trailing: str = "",
                              action: tuple[str, str, str] | None = None, action_enabled: bool = True) -> bool:
    """Agent 配置弹窗的小节标题(加粗放大), 其后紧跟卡片。

    ``info`` 加 ⓘ 悬停说明; ``trailing`` 右对齐浅色文字; ``action`` 是行尾的
    (ident, icon, tooltip) 图标按钮, 返回它是否被点击。
    """
    style = imgui.get_style()
    scale = max(.001, style.font_scale_main * style.font_scale_dpi)
    imgui.push_font(app.font_manager.bold_font, imgui.get_font_size() * 1.12 / scale)
    line_h = imgui.get_text_line_height()
    left, top = imgui.get_cursor_screen_pos()
    width = imgui.get_content_region_avail()[0]
    imgui.text(title)
    imgui.pop_font()
    if info:
        info_mark("##SectionInfo:" + title, info, title=title)
    metrics = RowMetrics.current()
    right = left + width
    clicked = False
    if action is not None:
        ident, icon, tip = action
        side = round(metrics.control * .85)
        right -= side + metrics.gap
        imgui.begin_disabled(not action_enabled)
        try:
            clicked = config_icon_button(ident, icon, side, pos=(left + width - side, top + (line_h - side) * .5))
        finally:
            imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(tip)
    if trailing:
        push_detail_font()
        try:
            draw_ellipsized_text(imgui.get_window_draw_list(), (left + width * .5, top), (right, top + line_h),
                                 trailing, get_theme().palette.text_muted, (1.0, .5))
        finally:
            imgui.pop_font()
    imgui.set_cursor_screen_pos((left, top + line_h + metrics.em * .35))
    return bool(clicked and action_enabled)


def config_icon_button(
    ident: str,
    icon: str,
    size: float,
    *,
    pos: tuple[float, float] | None = None,
) -> bool:
    """配置弹窗里的方形图标按钮(与行内文字按钮同一底色 + 白色图标); 可绝对定位。"""
    theme = get_theme()
    style = icon_button_style(
        theme.controls.buttons.default.fill,
        state((*_WHITE[:3], 0.85), _WHITE, _WHITE),
        rounding=theme.radius.control_inner,
    )
    btn = IconButton(style, ident)
    if pos is not None:
        btn.position(*pos)
    return btn.size(size, size).icon_size(size * 0.6).sound("switch").render(icon)


def draw_config_footer(ident: str, text: str, label: str) -> bool:
    """A line under a tab's last card: muted text and one button; returns True when the button is clicked."""
    metrics = RowMetrics.current()
    width = max(1.0, imgui.get_content_region_avail()[0])
    left, top = imgui.get_cursor_screen_pos()
    button = row_button_width(label)
    lo, hi = (left + metrics.pad * .5, top), (left + width - button - metrics.gap, top + metrics.control)
    push_detail_font()
    try:
        cut = draw_ellipsized_text(imgui.get_window_draw_list(), lo, hi, text, get_theme().palette.text_muted,
                                   (0.0, .5))
    finally:
        imgui.pop_font()
    if cut and mouse_hovering_rect(lo, hi):
        hover_card(text, anchor=(lo, hi))
    clicked = row_button(ident, label, ((left + width - button, top), (left + width, top + metrics.control)))
    imgui.set_cursor_screen_pos((left, top))
    imgui.dummy((width, metrics.control))
    return clicked


def _clip_code(text: str) -> str:
    if len(text) <= _CODE_PREVIEW_CHARS:
        return text
    return text[:_CODE_PREVIEW_CHARS] + "\n… (truncated)"


def _asset_line(name: str, mime_type: str, size_bytes: int) -> str:
    return _T("{name} — {mime_type}, {size_mb:.2f} MB").format(
        name=name,
        mime_type=mime_type,
        size_mb=size_bytes / (1024 * 1024),
    )


def _deadline_text(ticket: ApprovalTicketView) -> str:
    """How long the card waits: a chat's card waits for the user, others count down."""
    if ticket.waits_for_user:
        return _T("The task waits for your decision.")
    return _T("Auto-declines in {seconds}s").format(seconds=int(ticket.seconds_remaining()))


def _ticket_title(ticket: ApprovalTicketView | None, total: int) -> str:
    if ticket is not None and ticket.kind == APPROVAL_KIND_WORKSPACE_BIND:
        title = _T("Bind Coding Workspace")
    elif ticket is not None and ticket.kind == APPROVAL_KIND_MEMORY:
        title = _T("Remember this?")
    else:
        title = _T("Permission request")
    return title + f" (1/{total})" if total > 1 else title


class ApprovalOverlay:
    """待审请求的模态卡片; 逐个决定, 不会因点击面板其他位置被误拒。"""

    def __init__(self, app: "AIStudio", service: "AgentService") -> None:
        self.app = app
        self.service = service
        self._center = ApprovalCenter.get_instance()
        # The shared dialog shell owns the card's type, geometry and header.
        self._dialog = ModalDialog(_APPROVAL_MODAL_ID, "##ApprovalHeader", width=DETAIL_WIDTH)
        self._scope_choices: dict[str, str] = {}
        # 记忆卡片里被用户取消勾选的条目 id, 按票据记; 票据消失后清理。
        self._memory_unchecked: dict[str, set[str]] = {}
        # Generation tickets whose "approve within budget from now on" box is ticked.
        self._budget_opt_in: set[str] = set()
        self._scope_tile = EnumTile(enum_tile_style(), "##ApprovalScopeTile")
        # (theme style, dialog unit, scaled style): rebuilt only when either changes.
        self._scope_style: tuple[EnumTileStyle | None, float, EnumTileStyle | None] = (None, 0.0, None)
        self._code_markdown = MarkdownView()

    # ------------------------------------------------------------------
    def draw(self) -> None:
        tickets = self._center.snapshot()
        alive = {ticket.id for ticket in tickets}
        for ticket_id in tuple(self._scope_choices):
            if ticket_id not in alive:
                self._scope_choices.pop(ticket_id, None)
        for ticket_id in tuple(self._memory_unchecked):
            if ticket_id not in alive:
                self._memory_unchecked.pop(ticket_id, None)
        self._budget_opt_in &= alive

        popup_open = imgui.is_popup_open(_APPROVAL_MODAL_ID)
        if not tickets and not popup_open:
            return
        if tickets and not popup_open:
            imgui.open_popup(_APPROVAL_MODAL_ID, imgui.PopupFlags.NO_REOPEN)

        ticket = tickets[0] if tickets else None
        opened, closed = self._dialog.begin(self.app, _ticket_title(ticket, len(tickets)),
                                            "common/status/info", close_tooltip="Decline")
        try:
            if not opened:
                return
            if ticket is None:
                imgui.close_current_popup()
            else:
                self._draw_ticket(ticket, closed)
        finally:
            self._dialog.end()

    # ------------------------------------------------------------------
    def _draw_ticket(self, ticket: ApprovalTicketView, closed: bool) -> None:
        if closed:
            # Explicit close is the same one-request decline as the footer.
            # Returning here prevents another action from resolving this ticket.
            self._resolve(ticket, approved=False)
            return
        source = self._source_label(ticket)
        if source:
            _muted_wrapped(source)
        self._dialog.gap(6.0)

        payload = ticket.payload
        if isinstance(payload, WorkspaceBindDetails):
            # 专属卡片: 选择目录/拒绝双按钮, 不走通用 Allow/Decline 布局。
            self._draw_workspace_bind_ticket(ticket, payload)
            return
        if isinstance(payload, MemoryProposalDetails):
            # 专属卡片: 逐条勾选后保存, 回传勾选的 id。
            self._draw_memory_ticket(ticket, payload)
            return
        if isinstance(payload, MediaGenerationApprovalDetails):
            self._draw_media_details(payload)
        elif isinstance(payload, AssetBatchApprovalDetails):
            self._draw_asset_batch_details(payload)
        elif isinstance(payload, GenerationApprovalDetails):
            self._draw_model_details(payload)
        elif isinstance(payload, AttachmentTransferDetails):
            self._draw_attachment_details(payload)
        elif isinstance(payload, CodingApprovalDetails):
            self._draw_coding_details(payload)

        if ticket.notice:
            self._dialog.gap(4.0)
            _warning_wrapped(
                _T("Manual approval required: {reason}").format(
                    reason=_T(ticket.notice)
                )
            )

        scope = SCOPE_ONCE
        if ticket.kind in (APPROVAL_KIND_GENERATION, APPROVAL_KIND_CODING):
            scope = self._draw_scope_selector(ticket)
        elif ticket.kind == APPROVAL_KIND_ATTACHMENT:
            self._dialog.gap(4.0)
            _muted_wrapped(
                _T("Attachment transfers are approved once per request.")
            )
        opt_in = self._draw_budget_opt_in(ticket)

        self._dialog.gap(4.0)
        _muted_wrapped(_deadline_text(ticket))

        self._dialog.gap(10.0)
        choice = self._dialog.actions((
            DialogAction("decline", _T("Decline"), "##ApprovalDeny"),
            DialogAction("allow", _T("Allow"), "##ApprovalAllow", tone="primary", sound="switch"),
        ))
        if choice == "decline":
            self._resolve(ticket, approved=False)
        elif choice == "allow":
            if opt_in:
                self._enable_budget_auto_approve()
            self._resolve(ticket, approved=True, scope=scope)

    def _draw_budget_opt_in(self, ticket: ApprovalTicketView) -> bool:
        """Offer approving later generation within budget; True when the box is ticked.

        Shown on priced generation cards until the budget approves by itself.
        """

        if ticket.kind != APPROVAL_KIND_GENERATION or len(ticket.scopes) <= 1:
            return False
        manager = GenerationApprovalManager.get_instance()
        if manager.budget_policy().is_auto_approve_configured:
            return False
        policy = manager.budget_auto_approve_policy()
        self._dialog.gap(6.0)
        start_y = imgui.get_cursor_pos_y()
        changed, ticked = CustomWidgets.bool_toggle("##ApprovalBudgetOptIn", ticket.id in self._budget_opt_in)
        if changed:
            if ticked:
                self._budget_opt_in.add(ticket.id)
            else:
                self._budget_opt_in.discard(ticket.id)
        imgui.same_line()
        imgui.set_cursor_pos_y(start_y)
        imgui.begin_group()
        imgui.push_text_wrap_pos(imgui.get_cursor_pos_x()
                                 + max(self._dialog.px(_TEXT_MIN_W), imgui.get_content_region_avail()[0]))
        imgui.text(_T("From now on, approve generation within budget without asking"))
        imgui.pop_text_wrap_pos()
        _muted_wrapped(
            _T("Up to {request} Genesis CP per request, {session} per chat and {day} per day; "
               "reference images may be uploaded. Change it in Settings.").format(
                request=policy.max_credits_per_request,
                session=policy.max_credits_per_session,
                day=policy.max_credits_per_day,
            )
        )
        imgui.end_group()
        return ticket.id in self._budget_opt_in

    def _enable_budget_auto_approve(self) -> None:
        try:
            GenerationApprovalManager.get_instance().enable_budget_auto_approve()
        except (OSError, ValueError) as exc:
            logger.warning("Could not save automatic generation approval: %s", exc)
            self.app.push_error_message(_T("Could not save automatic generation approval"))

    def _draw_workspace_bind_ticket(
        self,
        ticket: ApprovalTicketView,
        details: WorkspaceBindDetails,
    ) -> None:
        """工作区绑定卡片: 说明 + 倒计时 + 「拒绝」/「选择目录…」。"""

        _warning_wrapped(
            _T(
                "No workspace directory is bound to this chat yet. "
                "Pick a directory to let the Agent continue."
            )
        )
        self._dialog.gap(6.0)
        imgui.text_wrapped(
            _T("Requested by tool: {tool}").format(tool=details.tool_name)
        )
        _muted_wrapped(
            _T(
                "After binding, this chat's file and command tools will "
                "read, modify, and run commands inside the selected "
                "directory (after your approval)."
            )
        )

        self._dialog.gap(4.0)
        _muted_wrapped(
            _T("Auto-declines in {seconds}s").format(
                seconds=int(ticket.seconds_remaining())
            )
        )

        self._dialog.gap(10.0)
        choice = self._dialog.actions((
            DialogAction("decline", _T("Decline"), "##WorkspaceBindDeny"),
            DialogAction("pick", _T("Select Directory…"), "##WorkspaceBindPick", tone="primary", sound="switch"),
        ))
        if choice == "decline":
            self._resolve(ticket, approved=False)
        elif choice == "pick":
            self._open_workspace_bind_picker(ticket.id)

    def _draw_memory_ticket(
        self,
        ticket: ApprovalTicketView,
        details: MemoryProposalDetails,
    ) -> None:
        """记忆卡片: 理由 + 逐条勾选 + 倒计时 + 「不保存」/「保存所选」。"""

        imgui.text_wrapped(
            _T("The Agent proposes remembering these notes for later conversations. Unticked entries are not saved.")
        )
        if details.reason:
            _muted_wrapped(_T("Reason: {reason}").format(reason=details.reason))
        self._dialog.gap(6.0)

        unchecked = self._memory_unchecked.setdefault(ticket.id, set())
        for entry in details.entries:
            imgui.push_id(entry.id)
            start_y = imgui.get_cursor_pos_y()
            changed, ticked = CustomWidgets.bool_toggle("##MemoryEntry", entry.id not in unchecked)
            if changed:
                if ticked:
                    unchecked.discard(entry.id)
                else:
                    unchecked.add(entry.id)
            imgui.same_line()
            imgui.set_cursor_pos_y(start_y)
            imgui.begin_group()
            scope_label = _T("Project memory") if entry.scope == SCOPE_PROJECT else _T("User memory")
            _muted_wrapped(f"{scope_label} · {_T(entry.kind, PROP_TCTX)}")
            imgui.push_text_wrap_pos(imgui.get_cursor_pos_x()
                                     + max(self._dialog.px(_TEXT_MIN_W), imgui.get_content_region_avail()[0]))
            imgui.text(entry.content)
            imgui.pop_text_wrap_pos()
            imgui.end_group()
            imgui.pop_id()
            self._dialog.gap(2.0)

        self._dialog.gap(4.0)
        _muted_wrapped(
            _T("Auto-declines in {seconds}s").format(
                seconds=int(ticket.seconds_remaining())
            )
        )

        selected = [entry.id for entry in details.entries if entry.id not in unchecked]
        self._dialog.gap(10.0)
        choice = self._dialog.actions((
            DialogAction("decline", _T("Don't save"), "##MemoryDeny"),
            DialogAction("save", _T("Save {count} selected").format(count=len(selected)), "##MemorySave",
                         tone="primary", sound="switch"),
        ))
        if choice == "decline":
            self._resolve(ticket, approved=False)
        elif choice == "save":
            self._center.resolve(
                ticket.id,
                approved=True,
                scope=SCOPE_ONCE,
                data=json.dumps(selected),
            )
            self._memory_unchecked.pop(ticket.id, None)
            if self._center.pending_count() == 0:
                imgui.close_current_popup()

    def _open_workspace_bind_picker(self, ticket_id: str) -> None:
        """打开目录选择对话框; 票据保持待审, 直到回调或超时落定。"""
        if getattr(self, "_workspace_picker_queued", False):
            return
        self._workspace_picker_queued = True
        ticket_id = str(ticket_id)

        def open_picker(_context):
            callback_id = ""
            try:
                if self.app.is_closed() or self.app.should_exit():
                    return
                ticket = next((value for value in self._center.snapshot() if value.id == ticket_id), None)
                if ticket is None or ticket.seconds_remaining() <= 0:
                    self.app.push_info_message(
                        _T("The binding request expired. Ask the Agent to try again.")
                    )
                    return
                callback_id = FileCallbackRegistry.register_callback(
                    lambda path: self._finish_workspace_bind(ticket_id, path)
                )
                if not callback_id:
                    self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
                    return
                result = bpy.ops.bas.directory_selector("INVOKE_DEFAULT", callback_id=callback_id)
                if not result.intersection({"RUNNING_MODAL", "FINISHED"}):
                    FileCallbackRegistry.unregister_callback(callback_id)
                    self.app.push_error_message(_T("Could not open the directory picker"))
            except Exception as exc:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Workspace approval directory picker failed")
                self.app.push_error_message(_T("Could not open the directory picker") + ": " + str(exc))
            finally:
                self._workspace_picker_queued = False

        # File browsers must open outside the ImGui draw callback. The Studio
        # TIMER owns the writable native host context.
        self.app.schedule_action(open_picker)

    def _finish_workspace_bind(self, ticket_id: str, path: object) -> None:
        """目录选择回调: 把路径写入票据终态; 网关侧完成实际绑定。

        对话框打开期间票据可能已超时/取消: resolve 返回 False 时放弃,
        仅气泡提示用户重试。
        """

        raw = str(path or "").strip()
        if not raw:
            return
        resolved = self._center.resolve(
            ticket_id,
            approved=True,
            scope=SCOPE_ONCE,
            data=raw,
        )
        if not resolved:
            self.app.push_info_message(
                _T("The binding request expired. Ask the Agent to try again.")
            )

    def _resolve(
        self,
        ticket: ApprovalTicketView,
        *,
        approved: bool,
        scope: str = SCOPE_ONCE,
    ) -> None:
        reason = ""
        if not approved:
            if ticket.kind == APPROVAL_KIND_ATTACHMENT:
                reason = "Attachment transfer approval was declined"
            elif ticket.kind == APPROVAL_KIND_CODING:
                reason = "Coding tool approval was declined by the user."
            elif ticket.kind == APPROVAL_KIND_WORKSPACE_BIND:
                reason = "Workspace binding was declined by the user."
            elif ticket.kind == APPROVAL_KIND_MEMORY:
                reason = "The user declined to save the proposed memory."
            else:
                reason = "Generation approval was declined"
        self._center.resolve(
            ticket.id,
            approved=approved,
            scope=scope,
            reason=reason,
        )
        self._scope_choices.pop(ticket.id, None)
        self._memory_unchecked.pop(ticket.id, None)
        self._budget_opt_in.discard(ticket.id)
        if self._center.pending_count() == 0:
            imgui.close_current_popup()

    def _source_label(self, ticket: ApprovalTicketView) -> str:
        if ticket.kind == APPROVAL_KIND_ATTACHMENT:
            return ""
        if not ticket.session_id or ticket.session_id == EXTERNAL_SESSION_ID:
            return _T("Requested by an external MCP client")
        # Tickets are filed under the permission identity; the origin names the asking subagent.
        session = ((self.service.get_session(ticket.origin_session_id) if ticket.origin_session_id else None)
                   or self.service.get_session(ticket.session_id))
        title = (
            str(session.display_title or session.task_name or session.id)
            if session is not None
            else ticket.session_id[:8]
        )
        if session is not None and session.kind == "subagent":
            # A delegated task asks on behalf of the conversation the user knows.
            owner = self.service.get_session(session.root_session_id or session.parent_session_id)
            if owner is not None:
                return _T("From chat: {title} · subtask: {task}").format(
                    title=_T(str(owner.display_title or owner.id)),
                    task=str(session.task_name or title))
        return _T("From chat: {title}").format(title=_T(title))

    def _draw_scope_selector(self, ticket: ApprovalTicketView) -> str:
        self._dialog.gap(6.0)
        imgui.text(_T("Authorization:"))
        if len(ticket.scopes) <= 1:
            if ticket.kind == APPROVAL_KIND_GENERATION:
                _muted_wrapped(
                    _T("Unknown-cost requests can only be allowed once.")
                )
            return SCOPE_ONCE
        self._dialog.gap(2.0)
        current = self._scope_choices.get(ticket.id, ticket.default_scope)
        items = [
            (scope, _T(label))
            for scope, label in _SCOPE_LABELS
            if scope in ticket.scopes
        ]
        changed, value = self._scope_tile.style(self._scope_tile_style()).columns(len(items)).render(
            items,
            current,
        )
        if changed:
            current = str(value)
            self._scope_choices[ticket.id] = current
        hints = (
            _CODING_SCOPE_HINTS
            if ticket.kind == APPROVAL_KIND_CODING
            else _SCOPE_HINTS
        )
        hint = hints.get(current, "")
        if hint:
            _muted_wrapped(_T(hint))
        return current

    def _scope_tile_style(self) -> EnumTileStyle:
        """The theme's tile style with rows sized for the dialog text."""
        base, unit = enum_tile_style(), self._dialog.px(1.0)
        cached_base, cached_unit, style = self._scope_style
        if style is None or cached_base is not base or cached_unit != unit:
            style = replace(base, item_height=40.0 * unit, padding=4.0 * unit, spacing=4.0 * unit)
            self._scope_style = (base, unit, style)
        return style

    # ------------------------------------------------------------------
    def _draw_cost(
        self,
        details: GenerationApprovalDetails | MediaGenerationApprovalDetails | AssetBatchApprovalDetails,
    ) -> None:
        cost = (
            str(details.estimated_credits)
            if details.estimated_credits is not None
            else _T("Unknown")
        )
        imgui.text_wrapped(
            _T("Estimated credits: {credits}").format(credits=cost)
        )
        if details.available_credits is not None:
            _muted_wrapped(
                _T("Current balance: {credits}").format(
                    credits=details.available_credits
                )
            )

    def _draw_media_details(
        self,
        details: MediaGenerationApprovalDetails,
    ) -> None:
        if details.assets:
            _warning_wrapped(
                _T(
                    "This action uploads local reference images and spends "
                    "account credits."
                )
            )
        else:
            _warning_wrapped(_T("This action spends account credits."))
        self._dialog.gap(6.0)
        media_label = (
            _T("Image")
            if details.generation_type == "IMAGE_GENERATION"
            else _T("Video")
        )
        imgui.text_wrapped(
            _T("Generation type: {media_type}").format(media_type=media_label)
        )
        imgui.text_wrapped(
            _T("Model: {model_name}").format(model_name=details.model_name)
        )
        for name, value in details.parameters:
            imgui.text_wrapped(
                f"{_T(name, PROP_TCTX)}: {_T(str(value), PROP_TCTX)}"
            )
        self._draw_cost(details)

        self._dialog.gap(6.0)
        imgui.text(_T("Prompt:"))
        _muted_wrapped(details.prompt[:_PROMPT_PREVIEW_CHARS])

        if details.assets:
            self._dialog.gap(6.0)
            imgui.text(
                _T("Reference images: {count}").format(
                    count=len(details.assets)
                )
            )
            for asset in details.assets[:_MAX_ASSET_ROWS]:
                _muted_wrapped(
                    _asset_line(asset.name, asset.mime_type, asset.size_bytes)
                )
            hidden = len(details.assets) - _MAX_ASSET_ROWS
            if hidden > 0:
                _muted_wrapped(_T("…and {count} more").format(count=hidden))

    def _draw_asset_batch_details(self, details: AssetBatchApprovalDetails) -> None:
        """One card for a create_3d_assets batch: what each object is, the models and the total cost."""
        if any(item.reference_path for item in details.assets):
            _warning_wrapped(
                _T("This action uploads local reference images and spends account credits.")
            )
        else:
            _warning_wrapped(_T("This action spends account credits."))
        self._dialog.gap(6.0)
        imgui.text_wrapped(
            _T("Make {count} 3D objects and place them in the scene").format(count=len(details.assets))
        )
        if details.image_model:
            _muted_wrapped(_T("Image model: {model}").format(model=details.image_model))
        _muted_wrapped(_T("3D model: {model}").format(model=details.model_model))
        self._draw_cost(details)
        self._dialog.gap(6.0)
        # A long batch scrolls with the dialog body; a nested list would scroll inside a scroll.
        for item in details.assets:
            imgui.text_wrapped(item.name)
            if item.reference_path:
                _muted_wrapped(_T("From your image: {name}").format(name=item.reference_name))
            else:
                _muted_wrapped(item.description[:_ASSET_DESCRIPTION_CHARS])

    def _draw_model_details(self, details: GenerationApprovalDetails) -> None:
        if details.is_text_input:
            _warning_wrapped(_T("This action spends account credits."))
        elif len(details.assets) > 1:
            _warning_wrapped(
                _T("This action uploads local reference images and spends account credits.")
            )
        else:
            _warning_wrapped(
                _T("This action uploads a local image and spends account credits.")
            )
        self._dialog.gap(6.0)
        imgui.text_wrapped(_T("Model: {model}").format(model=details.model_name))
        if details.is_text_input or details.assets:
            mode = _T("Text to 3D", PROP_TCTX) if details.is_text_input else _T(details.input_mode, PROP_TCTX)
            imgui.text_wrapped(
                _T("Input mode: {mode}").format(mode=mode)
            )
        if details.is_text_input:
            imgui.text_wrapped(_T("Prompt:"))
            _muted_wrapped(details.prompt)
            if details.negative_prompt:
                imgui.text_wrapped(_T("Negative Prompt", PROP_TCTX))
                _muted_wrapped(details.negative_prompt)
        elif details.assets:
            imgui.text_wrapped(
                _T("Reference images: {count}").format(count=len(details.assets))
            )
            # Every named view scrolls with the dialog body, never in a nested list.
            for asset in details.assets:
                name = (
                    f"{_T(asset.role_label)}: {asset.name}"
                    if asset.role else asset.name
                )
                imgui.text_wrapped(_asset_line(name, asset.mime_type, asset.size_bytes))
                _muted_wrapped(_T("Local path: {path}").format(path=asset.path))
        else:
            imgui.text_wrapped(_T("Image: {name}").format(name=details.image_name))
            _muted_wrapped(_T("Local path: {path}").format(path=details.image_path))
            _muted_wrapped(
                _T("File: {mime_type}, {size_mb:.2f} MB").format(
                    mime_type=details.image_mime_type,
                    size_mb=details.image_size_bytes / (1024 * 1024),
                )
            )
        self._dialog.gap(6.0)
        imgui.text_wrapped(
            _T("Face limit: {face_limit}").format(face_limit=details.face_limit)
        )
        imgui.text_wrapped(
            _T("Texture: {texture_type}").format(
                texture_type=_T(details.texture_type, PROP_TCTX)
            )
        )
        imgui.text_wrapped(
            _T("Texture quality: {quality}").format(
                quality=_T(details.texture_quality, PROP_TCTX)
            )
        )
        imgui.text_wrapped(
            _T("Match physical dimensions: {auto_size}").format(
                auto_size=_T(details.auto_size, PROP_TCTX)
            )
        )
        for name, value in details.parameters:
            imgui.text_wrapped(
                f"{_T(name, PROP_TCTX)}: {_T(str(value), PROP_TCTX)}"
            )
        self._draw_cost(details)

    def _draw_coding_details(self, details: CodingApprovalDetails) -> None:
        if details.action == "computer.control":
            self._draw_computer_details(details)
            return
        warning = _CODING_ACTION_WARNINGS.get(details.action)
        if warning:
            _warning_wrapped(_T(warning))
        self._dialog.gap(6.0)
        label = _CODING_ACTION_LABELS.get(details.action, details.action)
        imgui.text_wrapped(
            _T("Action: {action}").format(action=_T(label))
        )
        if details.title:
            # 静态标题 (内置场景工具的 approval_title 等) 有 zh_HANS 条目; 带文件名的
            # 动态标题查不到时 _T 原样返回。
            imgui.text_wrapped(_T(details.title))

        if details.action == "shell.run" and details.detail:
            self._draw_code_panel(f"```\n{_clip_code(details.detail)}\n```")
        elif details.action == "python.run" and details.detail:
            self._draw_code_panel(
                f"```python\n{_clip_code(details.detail)}\n```"
            )
        elif details.action in _JSON_DETAIL_ACTIONS and details.detail:
            self._draw_code_panel(
                f"```json\n{_clip_code(details.detail)}\n```"
            )
        elif (
            details.detail
            and details.action not in ("file.write", "file.edit")
        ):
            _muted_wrapped(details.detail)

        if details.diff:
            self._dialog.gap(6.0)
            imgui.text(_T("Changes:"))
            self._draw_code_panel(f"```diff\n{_clip_code(details.diff)}\n```")

    def _draw_computer_details(self, details: CodingApprovalDetails) -> None:
        """Say what will be clicked or typed where, and show it on the window."""
        if details.target_moves_pointer:
            _warning_wrapped(_T("This action moves your mouse and keyboard in Blender. Press Esc to stop it."))
        else:
            _muted_wrapped(_T("This runs in the background and does not move your mouse."))
        self._dialog.gap(6.0)
        if details.target_tool:
            target = ControlTarget(details.target_tool, label=details.target_label, app=details.target_app)
            imgui.text_wrapped(render(control_card_phrase(target), _T))
        else:
            imgui.text_wrapped(_T(details.title))
        if details.preview_path:
            self._dialog.gap(4.0)
            texture = TexturePool.get_tex_id_async(details.preview_path, max_dimension=1024)
            loaded = TexturePool.TEXTURE_MAP.get(details.preview_path)
            width = imgui.get_content_region_avail()[0]
            aspect = loaded.height / max(1, loaded.width) if loaded is not None else .6
            height = min(self._dialog.px(_PREVIEW_MAX_H), width * aspect)
            draw_width = height / aspect if aspect > 0 else width
            lo = imgui.get_cursor_screen_pos()
            imgui.image(texture, (draw_width, height))
            if details.marker is not None:
                center = (lo[0] + draw_width * details.marker[0], lo[1] + height * details.marker[1])
                color = action_color("control")
                dl = imgui.get_window_draw_list()
                px = self._dialog.px
                dl.add_circle(center, px(8.0), imgui.get_color_u32((*color[:3], .35)), 32, px(4.0))
                dl.add_circle(center, px(7.0), imgui.get_color_u32(color), 32, px(1.25))
        if details.detail and imgui.tree_node("##ComputerParameters", _T("Parameters")):
            _muted_wrapped(details.detail)
            imgui.tree_pop()

    def _draw_code_panel(self, markdown_text: str) -> None:
        """滚动代码面板: 承载命令/代码/diff, 超高时内部滚动。"""

        theme = get_theme()
        self._dialog.gap(4.0)
        inset = self._dialog.px(_CODE_PANEL_INSET)
        avail_w = imgui.get_content_region_avail()[0]
        content_h = self._code_markdown.measure(
            self.app,
            markdown_text,
            avail_w - 2.0 * inset,
        )
        panel_h = min(self._dialog.px(_CODE_PANEL_MAX_H), content_h + 2.0 * inset)
        imgui.push_style_color(imgui.Col.CHILD_BG, theme.palette.input_area_bg)
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, inset)
        if imgui.begin_child(
            "##CodingApprovalCode",
            (avail_w, panel_h),
            imgui.ChildFlags.NONE,
        ):
            imgui.set_cursor_pos((inset, inset))
            self._code_markdown.draw(
                self.app,
                markdown_text,
                wrap_width=avail_w - 2.0 * inset,
            )
        imgui.end_child()
        imgui.pop_style_var()
        imgui.pop_style_color()

    def _draw_attachment_details(
        self,
        details: AttachmentTransferDetails,
    ) -> None:
        _warning_wrapped(
            _T("This action sends local attachments to a remote MCP server.")
        )
        self._dialog.gap(6.0)
        imgui.text_wrapped(
            _T("MCP server: {server}").format(server=details.server_name)
        )
        imgui.text_wrapped(_T("Tool: {tool}").format(tool=details.tool_name))
        self._dialog.gap(6.0)
        for item in details.items[:_MAX_ASSET_ROWS]:
            _muted_wrapped(
                _asset_line(item.name, item.mime_type, item.size_bytes)
            )
        hidden = len(details.items) - _MAX_ASSET_ROWS
        if hidden > 0:
            _muted_wrapped(_T("…and {count} more").format(count=hidden))


class PermissionSettingsSection:
    """Agent 配置弹窗中的"权限与自动托管"卡片; 修改立即写盘并生效。"""

    _CAP_FIELDS = (
        ("max_credits_per_request", "Per-request cap", "Most credits one auto-approved request may spend", 5000),
        ("max_credits_per_session", "Per-chat cap", "Most credits auto-approval may spend in one chat", 20000),
        ("max_credits_per_day", "Daily cap", "Most credits auto-approval may spend in one day", 50000),
    )

    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self._cap_drafts: dict[str, int] = {}
        self._rows = SettingRows("##Permissions")
        self._rules_open = False

    def draw(self, session: "Session | None") -> None:
        palette = get_theme().palette
        manager = GenerationApprovalManager.get_instance()
        draw_config_section_title(self.app, _T("Permissions & Auto-Approval"),
                                  info=_T("Auto-approval budgets and rules saved from approval cards."))
        rows = self._rows
        metrics = rows.begin()
        try:
            error = manager.policy_error()
            if error:
                rows.note(_T("permissions.json is invalid: {error}").format(error=error), palette.danger)
            policy = manager.budget_policy()
            row = rows.row("auto", _T("Auto-approve generation within budget"), controls=toggle_width())
            if row_toggle("##PermAutoApprove", policy.auto_approve_within_budget, row.controls):
                policy = self._apply(manager, replace(policy, auto_approve_within_budget=not policy.auto_approve_within_budget))
            row = rows.row("uploads", _T("Auto-approve reference uploads"), controls=toggle_width(),
                           tip=_T("Auto-approval may upload reference images"))
            if row_toggle("##PermAllowUploads", policy.allow_reference_uploads, row.controls):
                policy = self._apply(manager, replace(policy, allow_reference_uploads=not policy.allow_reference_uploads))
            policy = self._draw_caps(rows, manager, policy, metrics.em * 8.0)
            if policy.auto_approve_within_budget and policy.max_credits_per_request is None:
                rows.note(_T("Set a per-request cap to enable auto-approval."), palette.warning)
            self._draw_rules(rows, manager, metrics.control)
            root_id = (session.root_session_id or session.id) if session is not None else ""
            session_grants = manager.session_rules(root_id) if root_id else ()
            if session_grants:
                clear = _T("Clear")
                row = rows.row("grants", _T("Session grants: {count}").format(count=len(session_grants)),
                               controls=row_button_width(clear))
                if row_button("##PermClearSessionGrants", clear, row.controls):
                    manager.clear_session(root_id)
            usage = manager.usage(root_id or EXTERNAL_SESSION_ID)
            rows.row("usage", _T("Committed today: {credits} credits").format(credits=usage.day_credits),
                     label_color=palette.text_muted)
        finally:
            rows.end()

    def _draw_caps(self, rows: SettingRows, manager: GenerationApprovalManager, policy: GenerationBudgetPolicy,
                   width: float) -> GenerationBudgetPolicy:
        """One row per credit cap; a slider at 0 reads Unlimited and is saved when released."""
        data = policy.to_dict()
        for key, label, tip, maximum in self._CAP_FIELDS:
            stored = data.get(key)
            current = self._cap_drafts.get(key, stored if isinstance(stored, int) else 0)
            row = rows.row(key, _T(label), controls=width, tip=_T(tip))
            (lo, hi) = row.controls
            imgui.set_cursor_screen_pos((lo[0], (lo[1] + hi[1] - imgui.get_frame_height()) * .5))
            imgui.set_next_item_width(width)
            changed, value = CustomWidgets.slider_int(f"##Perm_{key}", current, 0, maximum,
                                                      "%d" if current > 0 else _T("Unlimited"))
            if changed:
                self._cap_drafts[key] = int(value)
            if imgui.is_item_deactivated_after_edit():
                committed = self._cap_drafts.pop(key, int(value))
                updated = dict(policy.to_dict())
                updated[key] = committed if committed > 0 else None
                policy = self._apply(manager, GenerationBudgetPolicy.from_dict(updated))
        return policy

    def _draw_rules(self, rows: SettingRows, manager: GenerationApprovalManager, button: float) -> None:
        """Saved rules fold into one row; open, each rule has its own row with Delete."""
        rules = manager.saved_rules()
        row = rows.row("rules", _T("Saved permission rules"),
                       meta=_T("{count} rules").format(count=len(rules)) if rules else _T("None"),
                       chevron=self._rules_open if rules else None, clickable=bool(rules),
                       tip="" if rules else _T('No saved rules. "Always Allow" approvals are stored here.'))
        if row.clicked:
            self._rules_open = not self._rules_open
        if not (rules and self._rules_open):
            return
        palette = get_theme().palette
        for rule in rules:
            action_label = _ACTION_LABELS.get(rule.action)
            action_text = _T(action_label) if action_label else rule.action
            effect_text = _T(_EFFECT_LABELS.get(rule.effect.value, rule.effect.value))
            text = f"{effect_text} · {action_text} · {rule.resource}"
            if rule.max_credits_per_request is not None:
                text += f" · ≤{rule.max_credits_per_request}"
            imgui.push_id(rule.id)
            row = rows.row("rule:" + rule.id, text, controls=button, label_color=palette.text_muted, tip=text)
            if _remove_button("##PermRemoveRule", row.controls):
                try:
                    manager.remove_saved_rule(rule.id)
                except OSError as exc:
                    self.app.push_error_message(str(exc))
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Delete rule"))
            imgui.pop_id()

    def _apply(
        self,
        manager: GenerationApprovalManager,
        policy: GenerationBudgetPolicy,
    ) -> GenerationBudgetPolicy:
        try:
            manager.set_budget_policy(policy)
        except (OSError, ValueError) as exc:
            self.app.push_error_message(str(exc))
            return manager.budget_policy()
        return policy


def _remove_button(ident: str, slot: tuple[tuple[float, float], tuple[float, float]]) -> bool:
    """A square delete button filling a row's control slot."""
    theme = get_theme()
    (left, top), (right, bottom) = slot
    side = bottom - top
    return IconButton(
        icon_button_style(theme.controls.buttons.secondary.fill, state(theme.palette.danger),
                          rounding=theme.radius.control_inner),
        ident,
    ).position(right - side, top).size(side, side).icon_size(side * .55).render("common/actions/delete")


class MemorySettingsSection:
    """Agent 配置弹窗中的"记忆"卡片: 注入开关 + 两层条目 (折叠成一行, 展开后可删除)。"""

    def __init__(self, app: "AIStudio", service: "AgentService") -> None:
        self.app = app
        self.service = service
        self._rows = SettingRows("##Memory")
        self._open: dict[str, bool] = {}

    def draw(self) -> None:
        memory = self.service.memory
        palette = get_theme().palette
        draw_config_section_title(self.app, _T("Agent memory"), info=_T(
            "Approved notes are added to the system prompt of every conversation. "
            "The Agent proposes entries; you review them before they are saved."
        ))
        rows = self._rows
        metrics = rows.begin()
        try:
            row = rows.row("enabled", _T("Use approved memory in chats"), controls=toggle_width())
            if row_toggle("##MemoryEnabled", memory.enabled(), row.controls):
                try:
                    self.service.config.set_memory_enabled(not memory.enabled())
                except (OSError, ValueError) as exc:
                    self.app.push_error_message(str(exc))
            for scope, label in ((SCOPE_USER, _T("User memory (all projects)")),
                                 (SCOPE_PROJECT, _T("Project memory (this file)"))):
                entries = memory.entries(scope)
                opened = self._open.get(scope, False) and bool(entries)
                row = rows.row(scope, label, meta=_T("{count} notes").format(count=len(entries)) if entries else _T("None"),
                               chevron=opened if entries else None, clickable=bool(entries))
                if row.clicked:
                    self._open[scope] = not opened
                if scope == SCOPE_USER and memory.user_store.load_error:
                    rows.note(_T("memory.json is invalid: {error}").format(error=memory.user_store.load_error),
                              palette.warning)
                if opened:
                    for entry in entries:
                        self._draw_entry_row(rows, scope, entry, metrics.control)
        finally:
            rows.end()

    def _draw_entry_row(self, rows: SettingRows, scope: str, entry: "MemoryEntry", button: float) -> None:
        text = f"[{_T(entry.kind, PROP_TCTX)}] {entry.content}"
        imgui.push_id(f"{scope}:{entry.id}")
        row = rows.row(f"{scope}:{entry.id}", text, controls=button, label_color=get_theme().palette.text_muted,
                       tip=text)
        if _remove_button("##MemoryRemoveEntry", row.controls):
            try:
                self.service.memory.remove_now(scope, entry.id)
            except (OSError, ValueError) as exc:
                self.app.push_error_message(str(exc))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Delete entry"))
        imgui.pop_id()


__all__ = [
    "ApprovalOverlay",
    "MemorySettingsSection",
    "PermissionSettingsSection",
    "config_icon_button",
    "draw_config_footer",
    "draw_config_section_title",
]
