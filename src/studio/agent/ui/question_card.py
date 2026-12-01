"""Question selection on the shared conversation review surface."""
from __future__ import annotations

from typing import TYPE_CHECKING
from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from . import review_card as review
from .question_state import QuestionInteractionState, option_marker, split_recommended_label
from ...gui.app.themes import get_theme
from ...gui.controls import Button
from ...gui.paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ...gui.widgets import mouse_hovering_rect
from ....i18n import _T
from ..transcript import QuestionBlock

if TYPE_CHECKING:
    from ...panels.app import AIStudio
    from ..runtime.service import AgentService
    from ..sessions import Session

QuestionKey = tuple[str, int, str]
QuestionAction = tuple[str, str, list[dict], int]
OptionLayout = tuple[float, float, float, float, float, float, float, str, float, float, bool]


class QuestionCardView:
    """Keep unfinished choices per session, independently of panel visibility."""

    def __init__(self) -> None:
        self.state = QuestionInteractionState()
        self._errors: dict[tuple[str, int], str] = {}
        self._measurements = {}
        self._measure_font = None
        self._scroll_to_error = False
        self._visible_page: tuple[str, int, int] | None = None

    def clear_session(self, session_id: str) -> None:
        self.state.clear_session(session_id)
        for key in tuple(self._errors):
            if key[0] == str(session_id):
                self._errors.pop(key, None)

    def prune_sessions(self, live_session_ids: set[str]) -> None:
        for session_id in self.state.session_ids().difference(live_session_ids):
            self.clear_session(session_id)

    def height_hint(self, app: "AIStudio", session: "Session", width: float) -> tuple[float, float]:
        """Measure short questions and reserve a usable body at large font sizes."""
        with session.transcript.lock:
            block = session.pending_question()
        if not isinstance(block, QuestionBlock) or not block.questions:
            return 120.0, 220.0
        with review.regular_font(app):
            m = review.metrics()
            self.state.sync_block(session.id, block.uid)
            current = self.state.current_index(session.id, block.uid, len(block.questions))
            question = block.questions[current]
            key = self.state.question_key(session.id, block.uid,
                str(question.get("id") or f"question_{current + 1}"))
            inner_w = max(1.0, width - 2 * m.padding[0] - 2.0)
            body_w = max(1.0, inner_w - 2 * m.body_padding[0])
            fixed = (2 * m.padding[1] + 2.0 + m.header_height + m.gap
                     + self._footer_height(current, len(block.questions), inner_w)
                     + 2 * m.body_padding[1])
            content = self._text_height(str(question.get("question") or "").strip(), body_w)
            options = question.get("options", [])
            content += m.gap
            if options:
                content += m.font_size + m.gap
            for index, option in enumerate(options):
                if not isinstance(option, dict):
                    continue
                label, recommended = split_recommended_label(option.get("label") or option.get("id") or f"option_{index + 1}")
                content += self._option_layout(body_w, option_marker(index), label,
                    str(option.get("description") or "").strip(), recommended)[6] + m.gap
                if content > 2048.0:
                    break
            content += self._text_height(_T("Write your own"), body_w) + m.gap + self._custom_input_height()
            error = self._errors.get((session.id, block.uid), "")
            if error:
                content += m.gap + self._text_height(_T(error), body_w)
            minimum = fixed + m.font_size * 3.0
            return minimum, max(minimum, fixed + content)

    def _text_height(self, text: str, width: float) -> float:
        font = imgui.get_font()
        if font is not self._measure_font:
            self._measurements.clear()
            self._measure_font = font
        key = ("text", text, width, imgui.get_font_size())
        if key not in self._measurements:
            if len(self._measurements) >= 128:
                self._measurements.clear()
            self._measurements[key] = imgui.calc_text_size(text, False, width)[1]
        return self._measurements[key]

    def draw(self, app: "AIStudio", session: "Session", height: float,
             service: "AgentService") -> None:
        with session.transcript.lock:
            block = session.pending_question()
        if not isinstance(block, QuestionBlock) or block.status != "waiting":
            self.clear_session(session.id)
            return
        if not block.questions:
            return
        self.state.sync_block(session.id, block.uid)
        current = self.state.current_index(session.id, block.uid, len(block.questions))
        question = block.questions[current]
        key = self.state.question_key(session.id, block.uid,
                                      str(question.get("id") or f"question_{current + 1}"))
        action = None
        imgui.push_id(f"QuestionCard_{session.id}_{block.uid}")
        try:
            with review.regular_font(app), review.surface("##QuestionCard", height) as opened:
                if opened:
                    header_action = self._draw_header(app, session.id, block, current,
                                                       self.state.is_answered(key))
                    m = review.metrics()
                    footer_h = self._footer_height(current, len(block.questions))
                    body_h = max(1.0, imgui.get_content_region_avail()[1] - footer_h)
                    with review.body("##QuestionBody", body_h) as body_open:
                        if body_open:
                            # A newly shown question starts at its heading.
                            page = (session.id, block.uid, current)
                            if self._visible_page != page:
                                imgui.set_scroll_y(0.0)
                                self._visible_page = page
                            self._draw_question_body(app, session.id, block, current, question, key)
                            error = self._errors.get((session.id, block.uid), "")
                            if error:
                                imgui.dummy((0.0, m.gap))
                                imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.danger)
                                imgui.text_wrapped(_T(error))
                                imgui.pop_style_color()
                                if self._scroll_to_error:
                                    imgui.set_scroll_here_y(1.0)
                                    self._scroll_to_error = False
                    review.footer_separator()
                    footer_action = self._draw_footer(session.id, block, current,
                                                       self.state.is_answered(key), "")
                    action = header_action or footer_action
        finally:
            imgui.pop_id()
        if action is not None:
            self._resolve_action(service, session, action)

    def _header_layout(self, width: float, count: int, current: int) -> tuple[bool, str, float, float]:
        m = review.metrics()
        counter = f"{current + 1} / {count}" if count > 1 else ""
        counter_w = imgui.calc_text_size(counter)[0] if counter else 0.0
        nav_w = 3 * m.control_height + counter_w + 3 * m.gap
        inline = count > 1 and nav_w + m.gap + m.font_size * 2 <= width
        if not inline and counter_w + m.gap + m.control_height > width:
            counter, counter_w = "", 0.0
        right_w = nav_w if inline else m.control_height + (counter_w + m.gap if counter else 0.0)
        return inline, counter, counter_w, right_w

    def _draw_header(self, app: "AIStudio", session_id: str, block: QuestionBlock,
                     current: int, valid: bool) -> QuestionAction | None:
        m, t = review.metrics(), review.tokens()
        origin = tuple(imgui.get_cursor_screen_pos())
        width = imgui.get_content_region_avail()[0]
        inline, counter, counter_w, right_w = self._header_layout(width, len(block.questions), current)
        review.header_title(app, _T("Your choice"), reserved_right=right_w + m.gap)
        x = origin[0] + width - right_w
        if inline:
            imgui.set_cursor_screen_pos((x, origin[1]))
            imgui.begin_disabled(current == 0)
            previous = Button(t.secondary_style, "##QuestionPrevious").size(
                m.control_height, m.control_height).render("‹")
            imgui.end_disabled()
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Previous question"))
            x += m.control_height + m.gap
            imgui.get_window_draw_list().add_text(
                (x, origin[1] + (m.header_height - m.font_size) * .5),
                imgui.get_color_u32(t.muted), counter)
            x += counter_w + m.gap
            imgui.set_cursor_screen_pos((x, origin[1]))
            enabled = current < len(block.questions) - 1 and valid
            imgui.begin_disabled(not enabled)
            following = Button(t.secondary_style, "##QuestionNext").size(
                m.control_height, m.control_height).render("›")
            imgui.end_disabled()
            if imgui.is_item_hovered():
                request_item_tooltip(_T("Next question"))
            if previous:
                self.state.set_current(session_id, block.uid, current - 1)
            elif following:
                self.state.set_current(session_id, block.uid, current + 1)
        elif counter:
            imgui.get_window_draw_list().add_text(
                (x, origin[1] + (m.header_height - m.font_size) * .5),
                imgui.get_color_u32(t.muted), counter)
        imgui.set_cursor_screen_pos((origin[0] + width - m.control_height, origin[1]))
        if review.icon_button("##QuestionMore", "more", _T("More actions")):
            imgui.open_popup("##QuestionActions")
        cancel = False
        if imgui.begin_popup("##QuestionActions"):
            try:
                if len(block.questions) > 1 and not inline:
                    if imgui.menu_item(_T("Previous question"), enabled=current > 0)[0]:
                        self.state.set_current(session_id, block.uid, current - 1)
                    if imgui.menu_item(_T("Next question"), enabled=current < len(block.questions) - 1 and valid)[0]:
                        self.state.set_current(session_id, block.uid, current + 1)
                    imgui.separator()
                cancel = imgui.menu_item(_T("Cancel this run"))[0]
            finally:
                imgui.end_popup()
        review.finish_header(origin)
        return ("cancel", block.call_id, [], block.uid) if cancel else None

    def _draw_question_body(self, app: "AIStudio", session_id: str, block: QuestionBlock,
                            current: int, question: dict, question_key: QuestionKey) -> None:
        m = review.metrics()
        imgui.text_wrapped(str(question.get("question") or "").strip())
        imgui.dummy((0.0, m.gap))
        selected = self.state.selected_for(question_key)
        options = question.get("options", [])
        if options:
            mode = _T("Select all that apply") if question.get("multiple") else _T("Select one")
            imgui.push_style_color(imgui.Col.TEXT, review.tokens().muted)
            imgui.text(mode)
            imgui.pop_style_color()
            imgui.dummy((0.0, m.gap))
        for index, option in enumerate(options):
            if not isinstance(option, dict):
                continue
            option_id = str(option.get("id") or f"option_{index + 1}")
            label, recommended = split_recommended_label(option.get("label") or option_id)
            if self._draw_option_row(option_marker(index), label,
                    str(option.get("description") or "").strip(),
                    selected=option_id in selected, recommended=recommended,
                    ident=f"##QuestionOption_{question_key[2]}_{option_id}"):
                next_index = self.state.choose_option(question_key, option_id,
                    multiple=bool(question.get("multiple")), current_index=current,
                    question_count=len(block.questions))
                self.state.set_current(session_id, block.uid, next_index)
            imgui.dummy((0.0, m.gap))
        if not options and not self.state.custom_is_open(question_key):
            self.state.open_custom(question_key)
        imgui.text_wrapped(_T("Write your own"))
        imgui.dummy((0.0, m.gap))
        changed, text, activated = review.text_editor(
            f"##QuestionCustom_{question_key[2]}", self.state.custom_for(question_key),
            height=self._custom_input_height(), placeholder=_T("Enter your ideas or additional requirements..."))
        if activated:
            self.state.open_custom(question_key)
        if changed:
            self.state.set_custom(question_key, text)

    @staticmethod
    def _custom_input_height() -> float:
        m = review.metrics()
        return m.font_size * 2.0 + m.gap * 2.0

    def _option_layout(self, width: float, marker: str, label: str,
                       description: str, recommended: bool) -> OptionLayout:
        m = review.metrics()
        font = imgui.get_font()
        if font is not self._measure_font:
            self._measurements.clear()
            self._measure_font = font
        badge = _T("Recommended") if recommended else ""
        key = (width, m.font_size, m.control_height, marker, label, description, badge)
        result = self._measurements.get(key)
        if result is not None:
            return result
        pad = m.gap * 1.5
        marker_w = max(m.font_size, imgui.calc_text_size(marker)[0])
        text_x = pad + marker_w + m.gap * 1.5
        text_w = max(1.0, width - text_x - pad)
        label_h = imgui.calc_text_size(label, False, text_w)[1]
        desc_h = imgui.calc_text_size(description, False, text_w)[1] if description else 0.0
        badge_size = imgui.calc_text_size(badge) if badge else (0, 0)
        badge_w = min(text_w, badge_size[0] + m.gap * 1.5) if badge else 0
        inline = bool(badge) and imgui.calc_text_size(label)[0] + m.gap + badge_w <= text_w
        badge_h = badge_size[1] + m.gap * .5 if badge else 0
        heading_h = max(label_h, badge_h) if inline else label_h + (m.gap * .5 + badge_h if badge else 0)
        row_h = max(m.control_height, 2 * pad + heading_h + (m.gap * .5 + desc_h if description else 0))
        result = (pad, marker_w, text_x, text_w, label_h, heading_h, row_h, badge, badge_w, badge_h, inline)
        if len(self._measurements) >= 128:
            self._measurements.clear()
        self._measurements[key] = result
        return result

    def _draw_option_row(self, marker: str, label: str, description: str, *,
                         selected: bool, recommended: bool, ident: str) -> bool:
        m, t = review.metrics(), review.tokens()
        width = imgui.get_content_region_avail()[0]
        pad, marker_w, tx, tw, label_h, heading_h, row_h, badge, bw, bh, inline = self._option_layout(
            width, marker, label, description, recommended)
        clicked = imgui.invisible_button(ident, (width, row_h))
        hovered = imgui.is_item_hovered()
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        if not imgui.is_item_visible():
            return bool(clicked)
        dl = imgui.get_window_draw_list()
        fill = t.selected_fill if selected else t.option_hover if hovered else t.option_fill
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), t.option_radius, target="controls")
        if selected:
            draw_smooth_rect(dl, (lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                             imgui.get_color_u32(t.accent), t.option_radius, 1.0, target="controls")
        marker_pos = (lo[0] + pad + marker_w * .5, lo[1] + pad + m.font_size * .5)
        if selected:
            radius = m.font_size * .48
            dl.add_circle_filled(marker_pos, radius, imgui.get_color_u32(t.accent))
            cx, cy = marker_pos
            dl.add_polyline(((cx - radius * .5, cy), (cx - radius * .1, cy + radius * .4),
                             (cx + radius * .55, cy - radius * .4)),
                            imgui.get_color_u32((1, 1, 1, 1)), imgui.DrawFlags.NONE,
                            thickness=max(1.0, m.font_size / 12))
        else:
            mw = imgui.calc_text_size(marker)[0]
            dl.add_text((marker_pos[0] - mw * .5, lo[1] + pad), imgui.get_color_u32(t.muted), marker)
        x, y = lo[0] + tx, lo[1] + pad
        dl.add_text(imgui.get_font(), m.font_size, (x, y), imgui.get_color_u32(t.title), label, tw)
        if badge:
            bx = x + imgui.calc_text_size(label)[0] + m.gap if inline else x
            by = y if inline else y + label_h + m.gap * .5
            draw_smooth_rect_filled(dl, (bx, by), (bx + bw, by + bh),
                                    imgui.get_color_u32(t.recommended_fill), m.gap * .5, target="controls")
            badge_lo, badge_hi = (bx, by), (bx + bw, by + bh)
            inset = min(m.gap * .75, bw * .1)
            truncated = draw_ellipsized_text(dl, (bx + inset, by), (bx + bw - inset, by + bh),
                                            badge, t.recommended_text)
            if truncated and mouse_hovering_rect(badge_lo, badge_hi):
                request_item_tooltip(badge)
        if description:
            dl.add_text(imgui.get_font(), m.font_size, (x, y + heading_h + m.gap * .5),
                        imgui.get_color_u32(t.body_text), description, tw)
        return bool(clicked)

    def _footer_layout(self, current: int, count: int, width: float | None = None
                       ) -> tuple[tuple[str, str], tuple[float, float], bool]:
        m = review.metrics()
        labels = (_T("Skip"), _T("Submit selection") if current == count - 1 else _T("Next question"))
        widths = tuple(imgui.calc_text_size(label)[0] + m.gap * 3 for label in labels)
        available = imgui.get_content_region_avail()[0] if width is None else width
        stacked = sum(widths) + m.gap > available
        return labels, widths, stacked

    def _footer_height(self, current: int, count: int, width: float | None = None) -> float:
        m = review.metrics()
        _, _, stacked = self._footer_layout(current, count, width)
        return m.footer_gap + m.control_height * (2 if stacked else 1) + (m.gap if stacked else 0)

    def _draw_footer(self, session_id: str, block: QuestionBlock, current: int,
                     valid: bool, error: str) -> QuestionAction | None:
        m, t = review.metrics(), review.tokens()
        labels, widths, stacked = self._footer_layout(current, len(block.questions))
        origin = tuple(imgui.get_cursor_screen_pos())
        available = imgui.get_content_region_avail()[0]
        skip = Button(t.secondary_style, "##QuestionSkip").size(
            available if stacked else widths[0], m.control_height).render(labels[0])
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Continue without answering these questions"))
        if stacked:
            imgui.dummy((0, m.gap))
        else:
            imgui.set_cursor_screen_pos((origin[0] + available - widths[1], origin[1]))
        imgui.begin_disabled(not valid)
        finish = Button(t.primary_style, "##QuestionContinue").size(
            available if stacked else widths[1], m.control_height).render(labels[1])
        imgui.end_disabled()
        # Escape belongs to text editing/popups. Skipping questions is explicit.
        if skip:
            return "skip", block.call_id, [], block.uid
        if finish and valid:
            if current < len(block.questions) - 1:
                self.state.set_current(session_id, block.uid, current + 1)
            else:
                return "answer", block.call_id, self.state.answer_payload(
                    session_id, block.uid, block.questions), block.uid
        return None

    def _resolve_action(self, service: "AgentService", session: "Session", action: QuestionAction) -> None:
        action_name, call_id, answers, block_uid = action
        if action_name == "skip":
            ok, error = service.skip_question(session.id, call_id)
        elif action_name == "cancel":
            ok, error = service.cancel_question(session.id, call_id)
        else:
            ok, error = service.answer_question(session.id, call_id, answers)
        if ok:
            self.clear_session(session.id)
        else:
            self._errors[(session.id, int(block_uid))] = error
            self._scroll_to_error = True


__all__ = ["QuestionCardView"]
