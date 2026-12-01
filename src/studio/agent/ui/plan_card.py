"""Plan review on the shared conversation review surface."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from . import review_card
from .plan_state import PlanInteractionState
from ...gui.app.themes import get_theme
from ...gui.controls import Button
from ...gui.paint import draw_ellipsized_text
from ...training.observation import anchor as training_anchor
from ....i18n import _T
from ..markdown import MarkdownView
from ..markdown.theme import MarkdownStyle, get_style
from ..transcript import PlanBlock

if TYPE_CHECKING:
    from ...panels.app import AIStudio
    from ..runtime.service import AgentService
    from ..sessions import Session

PlanAction = tuple[str, str, str, int]
ActionMetrics = tuple[tuple[str, str], tuple[float, float], tuple[tuple[int, ...], ...]]


class _PlanMarkdownView(MarkdownView):
    """Use the conversation body color without altering other Markdown views."""

    def __init__(self) -> None:
        super().__init__()
        self._base_style: MarkdownStyle | None = None
        self._review_style: MarkdownStyle | None = None

    def _style(self, app: "AIStudio") -> MarkdownStyle:
        base = get_style(app.font_manager)
        if base is not self._base_style:
            self.clear()
            self._base_style = base
            body_color = imgui.color_convert_float4_to_u32(review_card.tokens().body_text)
            self._review_style = replace(
                base,
                heading_font=app.font_manager.medium_font,
                text_col=body_color,
                italic_col=body_color,
                quote_col=body_color,
                strong_col=imgui.color_convert_float4_to_u32((1.0, 1.0, 1.0, 1.0)),
            )
        return self._review_style

    def measure(self, app: "AIStudio", text: str, wrap_w: float) -> float:
        if not text:
            return 0.0
        return self._get_layout(app, text, max(60.0, wrap_w), self._style(app))[0].height

    def draw(self, app: "AIStudio", text: str, wrap_width: float | None = None) -> None:
        if not text:
            return
        width = imgui.get_content_region_avail()[0] if wrap_width is None else wrap_width
        style = self._style(app)
        layout, key = self._get_layout(app, text, max(60.0, width), style)
        origin = imgui.get_cursor_screen_pos()
        imgui.dummy((layout.width, layout.height))
        if imgui.is_item_visible():
            self._emit(style, layout, key, origin)


class PlanCardView:
    """Keep review drafts while the fixed controls remain outside the scroll area."""

    def __init__(self) -> None:
        self.state = PlanInteractionState()
        self._errors: dict[tuple[str, int], str] = {}
        self._markdown = _PlanMarkdownView()
        self._focus_feedback: tuple[str, int] | None = None
        self._reveal_details: set[tuple[str, int]] = set()
        self._action_metrics_cache = None
        self._height_hint_cache = None

    def clear_session(self, session_id: str) -> None:
        self.state.clear_session(session_id)
        for key in tuple(self._errors):
            if key[0] == str(session_id):
                self._errors.pop(key, None)
        if self._focus_feedback is not None and self._focus_feedback[0] == str(session_id):
            self._focus_feedback = None
        self._reveal_details = {key for key in self._reveal_details if key[0] != str(session_id)}

    def prune_sessions(self, live_session_ids: set[str]) -> None:
        for session_id in self.state.session_ids().difference(live_session_ids):
            self.clear_session(session_id)

    def height_hint(self, app: "AIStudio", session: "Session", width: float) -> tuple[float, float]:
        """Return a readable minimum and content height at the future card width.

        The host calls this before entering the card. Width must be explicit so
        its wider parent cannot incorrectly predict one row of footer buttons.
        """
        with session.transcript.lock:
            block = session.pending_plan()
        if not isinstance(block, PlanBlock) or block.status != "waiting":
            return 0.0, 0.0
        key = self.state.block_key(session.id, block.uid)
        editing = self.state.feedback_is_open(key)
        title = block.title.strip() or _T("Untitled plan")
        error = _T(self._errors.get(key, ""))
        with review_card.regular_font(app):
            metrics = review_card.metrics()
            font = imgui.get_font()
            inner_width = max(1.0, width - 2.0 * metrics.padding[0] - 2.0)
            body_width = max(1.0, inner_width - 2.0 * metrics.body_padding[0])
            labels, _widths, rows = self._action_metrics(editing, width=inner_width)
            footer_h = len(rows) * metrics.control_height + max(0, len(rows) - 1) * metrics.gap
            signature = (width, metrics, title, block.content, error, bool(block.saved_path), editing, labels,
                         _T("Requested changes"))
            cached = self._height_hint_cache
            if cached is not None and cached[0] is font and cached[1] == signature:
                return cached[2]
            fixed = (2.0 * metrics.padding[1] + 2.0 + metrics.header_height + metrics.gap
                     + metrics.footer_gap + footer_h)
            body_padding = 2.0 * metrics.body_padding[1]
            minimum = fixed + metrics.font_size * 3.0 + body_padding
            content = imgui.calc_text_size(title, False, body_width)[1] + metrics.gap
            content += self._markdown.measure(app, block.content, body_width)
            if error:
                content += metrics.gap + imgui.calc_text_size(error, False, body_width)[1]
            if block.saved_path:
                content += metrics.font_size + metrics.gap * 2.0
            if editing:
                content += metrics.gap * 2.0 + metrics.font_size + self._feedback_input_height(metrics.font_size)
            result = minimum, max(minimum, fixed + content + body_padding)
            self._height_hint_cache = font, signature, result
            return result

    def draw(self, app: "AIStudio", session: "Session", height: float, service: "AgentService") -> None:
        with session.transcript.lock:
            block = session.pending_plan()
        if not isinstance(block, PlanBlock) or block.status != "waiting":
            self.clear_session(session.id)
            return

        self.state.sync_block(session.id, block.uid)
        block_key = self.state.block_key(session.id, block.uid)
        action: PlanAction | None = None
        imgui.push_id(f"PlanCard_{session.id}_{block.uid}")
        try:
            with review_card.regular_font(app), review_card.surface("##PlanCard", height) as opened:
                if opened:
                    position, size = imgui.get_window_pos(), imgui.get_window_size()
                    training_anchor(app, "genesis.review", (*position, *size))
                    header_action = self._draw_header(app, block)
                    metrics = review_card.metrics()
                    footer_h = self._footer_height(block, block_key, "")
                    body_h = max(1.0, imgui.get_content_region_avail()[1] - footer_h - metrics.footer_gap)
                    with review_card.body("##PlanBody", body_h) as body_opened:
                        if body_opened:
                            self._draw_body(app, block)
                            self._draw_review_details(block, block_key)
                    review_card.footer_separator()
                    footer_action = self._draw_action_row(block, block_key, app=app)
                    action = header_action or footer_action
        finally:
            imgui.pop_id()

        if action is not None:
            self._resolve_action(service, session, action)

    def _draw_header(self, app: "AIStudio", block: PlanBlock) -> PlanAction | None:
        metrics = review_card.metrics()
        origin = imgui.get_cursor_screen_pos()
        width = imgui.get_content_region_avail()[0]
        review_card.header_title(
            app, _T("Plan awaiting approval"),
            reserved_right=metrics.control_height + metrics.gap, symbol="tasks",
        )
        imgui.set_cursor_screen_pos((origin[0] + width - metrics.control_height, origin[1]))
        if review_card.icon_button("##PlanMore", "more", _T("More review actions")):
            imgui.open_popup("##PlanMoreMenu")

        action: PlanAction | None = None
        if imgui.begin_popup("##PlanMoreMenu"):
            try:
                if imgui.menu_item(_T("Save as Markdown"))[0]:
                    action = "save", block.call_id, "", block.uid
                imgui.separator()
                if imgui.menu_item(_T("Cancel this run"))[0]:
                    action = "cancel", block.call_id, "", block.uid
                if imgui.is_item_hovered():
                    request_item_tooltip(_T("Cancel plan and end this run"))
            finally:
                imgui.end_popup()
        review_card.finish_header(origin)
        return action

    def _draw_body(self, app: "AIStudio", block: PlanBlock) -> None:
        title = block.title.strip() or _T("Untitled plan")
        imgui.push_style_color(imgui.Col.TEXT, review_card.tokens().title)
        try:
            imgui.text_wrapped(title)
        finally:
            imgui.pop_style_color()
        imgui.dummy((0.0, review_card.metrics().gap))
        if block.content:
            self._markdown.draw(app, block.content)

    def _draw_review_details(self, block: PlanBlock, block_key: tuple[str, int]) -> None:
        gap = review_card.metrics().gap
        error = self._errors.get(block_key, "")
        if error:
            imgui.dummy((0.0, gap))
            imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.danger)
            try:
                imgui.text_wrapped(_T(error))
            finally:
                imgui.pop_style_color()
        if block.saved_path:
            imgui.dummy((0.0, gap))
            self._draw_saved_path_row(block.saved_path)
        if block_key in self._reveal_details:
            # A failed submission or successful save must be visible even when
            # the plan above is long; retain the editable feedback below it.
            imgui.set_scroll_here_y(1.0)
            self._reveal_details.discard(block_key)
        if self.state.feedback_is_open(block_key):
            imgui.dummy((0.0, gap))
            self._draw_feedback_editor(block_key)

    def _draw_saved_path_row(self, path: str) -> None:
        metrics = review_card.metrics()
        origin = imgui.get_cursor_screen_pos()
        width = max(1.0, imgui.get_content_region_avail()[0])
        row_h = metrics.font_size + metrics.gap
        shown = _T("Saved to:") + " " + path
        draw_ellipsized_text(
            imgui.get_window_draw_list(), origin,
            (origin[0] + width, origin[1] + row_h), shown,
            review_card.tokens().body_text, (0.0, 0.5),
        )
        imgui.dummy((width, row_h))
        if imgui.is_item_hovered():
            request_item_tooltip(path)

    def _draw_feedback_editor(self, block_key: tuple[str, int]) -> None:
        metrics = review_card.metrics()
        imgui.text(_T("Requested changes"))
        imgui.dummy((0.0, metrics.gap))
        feedback = self.state.feedback_for(block_key)
        focus = self._focus_feedback == block_key
        changed, feedback, _activated = review_card.text_editor(
            "##PlanFeedback", feedback,
            height=self._feedback_input_height(metrics.font_size),
            placeholder=_T("Describe the changes you want..."), focus=focus)
        if focus:
            self._focus_feedback = None
            imgui.set_scroll_here_y(1.0)
        if changed:
            self.state.set_feedback(block_key, feedback)

    @staticmethod
    def _feedback_input_height(font_size: float) -> float:
        return max(96.0, font_size * 4.0)

    def _footer_height(self, block: PlanBlock, block_key: tuple[str, int], error: str) -> float:
        """Only action rows reserve footer space; variable content scrolls above."""
        _labels, _widths, rows = self._action_metrics(self.state.feedback_is_open(block_key))
        metrics = review_card.metrics()
        return len(rows) * metrics.control_height + max(0, len(rows) - 1) * metrics.gap

    def _draw_action_row(self, block: PlanBlock, block_key: tuple[str, int],
                         app: AIStudio | None = None) -> PlanAction | None:
        metrics, tokens = review_card.metrics(), review_card.tokens()
        editing = self.state.feedback_is_open(block_key)
        labels, widths, rows = self._action_metrics(editing)
        origin = imgui.get_cursor_pos()
        available = imgui.get_content_region_avail()[0]
        ids = ("##PlanReviseBtn", "##PlanFeedbackSubmit" if editing else "##PlanApproveBtn")
        valid = not editing or bool(self.state.feedback_for(block_key).strip())
        clicks = [False, False]
        for row_index, row in enumerate(rows):
            row_width = sum(widths[index] for index in row) + metrics.gap * (len(row) - 1)
            x = origin[0] + max(0.0, available - row_width)
            y = origin[1] + row_index * (metrics.control_height + metrics.gap)
            for index in row:
                imgui.set_cursor_pos((x, y))
                disabled = index == 1 and not valid
                imgui.begin_disabled(disabled)
                try:
                    clicked = (
                        Button(tokens.primary_style if index == 1 else tokens.secondary_style, ids[index])
                        .size(widths[index], metrics.control_height).render(labels[index])
                    )
                    clicks[index] = bool(clicked and not disabled)
                    if app is not None and index == 1 and not editing:
                        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                        training_anchor(app, "genesis.approve", (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]))
                finally:
                    imgui.end_disabled()
                x += widths[index] + metrics.gap
        occupied = len(rows) * metrics.control_height + (len(rows) - 1) * metrics.gap
        imgui.set_cursor_pos((origin[0], origin[1] + occupied))
        imgui.dummy((0.0, 0.0))

        if clicks[0]:
            if editing:
                self.state.close_feedback(block_key)
            else:
                self.state.open_feedback(block_key)
                self._focus_feedback = block_key
        elif clicks[1]:
            if editing:
                return "reject", block.call_id, self.state.feedback_for(block_key).strip(), block.uid
            return "approve", block.call_id, "", block.uid
        return None

    def _action_metrics(self, editing: bool = False, width: float | None = None) -> ActionMetrics:
        """Measure with the same current font and size as the rendered buttons."""
        labels = ((_T("Back to plan"), _T("Submit revisions")) if editing
                  else (_T("Revise plan"), _T("Approve and execute")))
        available = max(1.0, imgui.get_content_region_avail()[0] if width is None else width)
        metrics = review_card.metrics()
        font, size = imgui.get_font(), imgui.get_font_size()
        cached = self._action_metrics_cache
        signature = (size, available, labels, metrics.gap, metrics.control_height)
        if cached is not None and cached[0] is font and cached[1] == signature:
            return cached[2]
        widths = tuple(min(available, max(metrics.control_height * 2.0,
                           imgui.calc_text_size(label)[0] + metrics.gap * 3.0)) for label in labels)
        rows = ((0, 1),) if sum(widths) + metrics.gap <= available else ((0,), (1,))
        if len(rows) > 1:
            widths = (available, available)
        result = labels, widths, rows
        self._action_metrics_cache = (font, signature, result)
        return result

    def _resolve_action(self, service: "AgentService", session: "Session", action: PlanAction) -> None:
        action_name, call_id, feedback, block_uid = action
        if action_name == "approve":
            ok, error = service.approve_plan(session.id, call_id)
        elif action_name == "reject":
            ok, error = service.reject_plan(session.id, call_id, feedback)
        elif action_name == "save":
            ok, error = service.save_plan_markdown(session.id, call_id)
            key = self.state.block_key(session.id, block_uid)
            if ok:
                self._errors.pop(key, None)
            else:
                self._errors[key] = error
            self._reveal_details.add(key)
            return
        else:
            ok, error = service.cancel_plan(session.id, call_id)
        key = self.state.block_key(session.id, block_uid)
        if ok:
            self._errors.pop(key, None)
            self.clear_session(session.id)
        else:
            self._errors[key] = error
            self._reveal_details.add(key)


__all__ = ["PlanCardView"]
