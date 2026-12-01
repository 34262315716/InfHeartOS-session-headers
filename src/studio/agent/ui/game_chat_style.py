"""Game communication surfaces without changing the application's font size."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace

from slimgui import imgui

from ..markdown import MarkdownView
from ..markdown.theme import get_style
from ..markdown.layout import _Measurer, _TOKEN_RE
from ...gui.app.themes import get_theme
from ...gui.paint import draw_smooth_rect_filled
from .chat_palette import chat_visuals, readable_chat_color


def chat_body_font(font_manager):
    return (getattr(font_manager, "heavy_font", None)
            or getattr(font_manager, "bold_font", None) or imgui.get_font())


@contextmanager
def scaled_chat_font(multiplier: float):
    """Scale the current face once while retaining ImGui's display scale."""
    font, size = imgui.get_font(), imgui.get_font_size()
    imgui.push_font(None, 100.0)
    scale = imgui.get_font_size() / 100.0
    imgui.pop_font()
    imgui.push_font(font, size * multiplier / max(.01, scale))
    try:
        yield
    finally:
        imgui.pop_font()


@contextmanager
def chat_font(font_manager, multiplier: float = 1.0):
    """Measurement, wrapping and rendering share the same face and current size."""
    font, size = chat_body_font(font_manager), imgui.get_font_size()
    # PushFont takes unscaled size; GetFontSize includes accessibility/DPI scale.
    # Match Markdown's measurer so a 200% UI does not accidentally scale twice.
    imgui.push_font(None, 100.0)
    scale = imgui.get_font_size() / 100.0
    imgui.pop_font()
    imgui.push_font(font, size * multiplier / max(.01, scale))
    try:
        yield
    finally:
        imgui.pop_font()


def draw_chat_bubble(dl, pmin, pmax, *, user=False, tail=True):
    visuals = chat_visuals()
    fill = imgui.color_convert_float4_to_u32(visuals["user_bubble" if user else "bubble"])
    radius = min(20.0, (pmax[1] - pmin[1]) * .45)
    if tail:
        # Overlap the triangle with the body to avoid an anti-aliased seam.
        top = pmin[1] + min(18.0, (pmax[1] - pmin[1]) * .3)
        edge, direction = (pmax[0], 1.0) if user else (pmin[0], -1.0)
        dl.add_triangle_filled((edge - direction * 4.0, top - 3.0),
                               (edge + direction * 7.0, top - 3.0),
                               (edge - direction * 2.0, top + 10.0), fill)
    draw_smooth_rect_filled(dl, pmin, pmax, fill, radius, target="surfaces")


class ChatMarkdownView(MarkdownView):
    """Keep Markdown links/code interactions on the current conversation palette."""

    def __init__(self, *, user=False):
        super().__init__()
        self.user = user
        self._theme = None
        self._body_font = None
        self._mono_font = None
        self._base_style = None
        self._chat_style = None
        self._plain_widths = {}

    def clear(self):
        super().clear()
        self._plain_widths.clear()

    def _style(self, app):
        base = get_style(app.font_manager)
        font = chat_body_font(app.font_manager)
        theme = get_theme()
        if (base is not self._base_style or font is not self._body_font
                or base.mono_font is not self._mono_font or theme is not self._theme):
            # Markdown's shared cache predates per-surface fonts. This view
            # owns its cache and invalidates it when the actual face changes.
            self.clear()
            self._theme = theme
            self._body_font = font
            self._mono_font = base.mono_font
            self._base_style = base
            u32 = imgui.color_convert_float4_to_u32
            visuals = chat_visuals(theme)
            text, muted, body = visuals["text"], visuals["muted"], visuals["body"]
            code_bg = visuals["media"]
            syntax = tuple(u32(readable_chat_color(visuals[key], code_bg, text)) for key in (
                "text", "muted", "warning", "user_accent", "accent", "success", "accent", "user_accent", "muted"))
            self._chat_style = replace(base,
                body_font=font, bold_font=font, heading_font=font,
                text_col=u32(body), strong_col=u32(visuals["emphasis"]),
                italic_col=u32(body), muted_col=u32(muted),
                quote_col=u32(body), link_col=u32(visuals["link"]),
                link_hover_col=u32(visuals["link_hover"]),
                inline_code_col=u32(text), inline_code_bg=u32(visuals["slot"]),
                code_col=u32(text), code_bg=u32(code_bg), syntax_cols=syntax,
                code_border=u32(visuals["border"]), quote_bar=u32(visuals["accent"]),
                hr_col=u32(visuals["border"]), table_border=u32(visuals["border"]),
                table_header_bg=u32(visuals["hover"]))
            if self.user:
                # User links share their orange bubble's white text while
                # retaining the normal code surfaces and selection geometry.
                self._chat_style = replace(self._chat_style,
                    text_col=u32(visuals["user_body"]), strong_col=u32(visuals["user_body"]),
                    italic_col=u32(visuals["user_body"]), quote_col=u32(visuals["user_body"]),
                    link_col=u32(visuals["user_body"]), link_hover_col=u32(visuals["user_body"]))
        return self._chat_style

    def measure(self, app, text, wrap_w):
        if not text:
            return 0.0
        return self._get_layout(app, text, max(60.0, wrap_w), self._style(app))[0].height

    def compact_width(self, app, text, maximum):
        """Shrink to painted Markdown bounds, including emphasis and links.

        Tables and code surfaces already occupy their readable wrap width;
        their backgrounds naturally keep that width. No markup heuristics or
        remeasurement of the visible link's hidden URL is needed.
        """
        maximum = max(60.0, maximum)
        layout, _ = self._get_layout(app, text, maximum, self._style(app))
        return min(maximum, max(60.0, layout.content_width + 2.0))

    def plain_width(self, app, text):
        """Return the natural width of plain text, including CJK rounding.

        A transcript block may contain deliberate line breaks.  Measuring the
        whole string as one token stream would add every line's width together,
        making a two-line reply reserve the full conversation row even when
        each line is short.  The compact bubble needs the widest line instead.
        """
        style = self._style(app)
        cached = self._plain_widths.get(text)
        if cached is not None:
            return cached
        measurer = _Measurer()
        try:
            lines = text.splitlines() or [""]
            width = max(
                (sum(measurer.width(style.body_font, style.base_size, token)
                     for token in _TOKEN_RE.findall(line)) + 2.0)
                for line in lines
            )
        finally:
            measurer.end()
        if len(self._plain_widths) >= 192:
            self._plain_widths.clear()
        self._plain_widths[text] = width
        return width

    def draw(self, app, text, wrap_width=None, *, selection_controller=None, selection_key=None):
        if not text:
            return
        wrap = max(60.0, wrap_width if wrap_width is not None else imgui.get_content_region_avail()[0])
        style = self._style(app)
        layout, key = self._get_layout(app, text, wrap, style)
        origin = imgui.get_cursor_screen_pos()
        imgui.dummy((layout.width, layout.height))
        if imgui.is_item_visible():
            if selection_controller is not None:
                exclusions = tuple(((origin[0] + area.x, origin[1] + area.y),
                                    (origin[0] + area.x + area.w, origin[1] + area.y + area.h))
                                   for area in layout.copies)
                selection_controller.interact(selection_key, layout.selection, origin, layout.width, layout.height,
                                              exclusions=exclusions)
            self._emit(style, layout, key, origin,
                       suppress_links=selection_controller.suppress_links if selection_controller else False)
            if selection_controller is not None:
                selection_controller.paint(selection_key, layout.selection, origin)
