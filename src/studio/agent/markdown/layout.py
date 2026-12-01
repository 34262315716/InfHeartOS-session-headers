"""布局引擎: AST + 换行宽度 → 绝对定位图元列表(坐标相对块原点)。

只在 文本/宽度/字号/主题 变化时运行; 每帧仅回放图元并做 Y 轴裁剪,
不做任何文本测量。测量走 token 宽度全局缓存, 常用词跨消息复用。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from slimgui import imgui

from ...panels.utils import _T
from ..text_selection import SelectionDocument, SelectionRun
from . import parser as md
from . import syntax as syn
from .theme import MarkdownStyle

# Han/kana/fullwidth text wraps by character. Hangul deliberately remains
# whitespace-delimited: Korean prefers word boundaries, with _hard_split
# handling a word only when it exceeds the entire available width.
_CJK = (
    "\u2e80-\u303f\u3040-\u30ff\u31c0-\u33ff\u3400-\u4dbf"
    "\u4e00-\u9fff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef"
)
_TOKEN_RE = re.compile(f"[ \\t]+|[{_CJK}]|[^\\s{_CJK}]+")
_CODE_PART_RE = re.compile(r"\n|[ \t]+|[^ \t\n]+")


# Closing punctuation never starts a line; the character before it moves down with it.
_NO_LINE_START = frozenset("，。、；：！？）」』】》〉’”…,.;:!?)]}")


def wrap_plain_text(text: str, width: float, measure: Callable[[str], float]) -> str:
    """Insert line breaks the way chat Markdown wraps: Han and kana per character, other words at spaces.

    ImGui's own wrapping breaks only at spaces, so a CJK sentence with a spaced
    number ("已连续执行 2 轮…") breaks right after the number. A word wider than
    the whole line is cut by character.
    """
    lines: list[str] = []
    for paragraph in str(text).split("\n"):
        line = ""
        for token in _TOKEN_RE.findall(paragraph):
            if line and measure(line + token) > width:
                if token in _NO_LINE_START and len(line) > 1 and not line[-1].isspace():
                    lines.append(line[:-1].rstrip())
                    line = line[-1] + token
                else:
                    lines.append(line.rstrip())
                    line = "" if token.isspace() else token
            else:
                line += token
            while measure(line) > width and len(line) > 1:
                cut = len(line) - 1
                while cut > 1 and measure(line[:cut]) > width:
                    cut -= 1
                lines.append(line[:cut])
                line = line[cut:]
        lines.append(line.rstrip())
    return "\n".join(lines)

_H_SIZES = {1: 1.55, 2: 1.35, 3: 1.2, 4: 1.08, 5: 1.0, 6: 0.92}
_CODE_SCALE = 0.88
_BULLETS = ("•", "▪", "⁃")


def _code_units(spans: tuple[syn.SyntaxSpan, ...]):
    """Yield whitespace/newline units and color-fragmented non-space words.

    Keeping adjacent syntax fragments in one word prevents a wrap between a
    function name and its punctuation merely because their colors differ.
    """
    word: list[tuple[str, int]] = []
    for span in spans:
        for match in _CODE_PART_RE.finditer(span.text):
            part = match.group(0)
            if part == "\n":
                if word:
                    yield "word", word
                    word = []
                yield "newline", ()
            elif part[0] in " \t":
                if word:
                    yield "word", word
                    word = []
                yield "space", ((part, span.kind),)
            elif word and word[-1][1] == span.kind:
                previous, kind = word[-1]
                word[-1] = (previous + part, kind)
            else:
                word.append((part, span.kind))
    if word:
        yield "word", word


# ---------------------------------------------------------------------------
# 图元
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TextPrim:
    x: float
    y: float
    w: float
    h: float
    font: object
    size: float
    col: int
    text: str
    wrap_w: float = 0.0
    link_gid: int = -1


@dataclass(slots=True)
class RectPrim:
    x: float
    y: float
    w: float
    h: float
    col: int
    rounding: float = 0.0
    filled: bool = True
    thickness: float = 1.0


@dataclass(slots=True)
class LinkArea:
    x: float
    y: float
    w: float
    h: float
    url: str
    gid: int


@dataclass(slots=True)
class CodeCopyArea:
    x: float  # 按钮左上角(相对块原点)
    y: float
    w: float
    h: float
    code: str
    label_normal: str
    label_normal_w: float
    label_done: str
    label_done_w: float
    label_size: float


@dataclass(slots=True)
class MarkdownLayout:
    width: float
    height: float
    prims: list  # 按 y 稳定排序, 供渲染期二分定位可见区间(native 可用时为空)
    ys: list[float]  # prims 对应的 y 数组(bisect 用)
    max_h: float  # 最高图元高度, 决定二分下界的回看距离
    links: list[LinkArea]
    copies: list[CodeCopyArea]
    native: object | None = None  # slimgui PrimList; 存在时渲染走单次 C++ 回放
    selection: SelectionDocument | None = None
    content_width: float = 0.0  # painted extent, retained when native takes prims


# ---------------------------------------------------------------------------
# 测量
# ---------------------------------------------------------------------------

_width_cache: dict[tuple, float] = {}
_WIDTH_CACHE_CAP = 60000


class _Measurer:
    """布局期文本宽度测量。push_font 按 (字体,字号) 分组, token 宽度全局缓存。"""

    def __init__(self) -> None:
        self._scale: float | None = None
        self._pushed = False
        self._cur: tuple[int, float] | None = None

    def _global_scale(self) -> float:
        # push_font 接收全局缩放前的 base 值, 而我们全程使用最终像素尺寸
        if self._scale is None:
            imgui.push_font(None, 100.0)
            self._scale = imgui.get_font_size() / 100.0
            imgui.pop_font()
        return self._scale

    def begin(self, font, size: float) -> None:
        key = (id(font), size)
        if self._cur == key:
            return
        self.end()
        imgui.push_font(font, size / self._global_scale())
        self._pushed = True
        self._cur = key

    def end(self) -> None:
        if self._pushed:
            imgui.pop_font()
            self._pushed = False
            self._cur = None

    def width(self, font, size: float, text: str) -> float:
        key = (id(font), int(size * 2), text)
        w = _width_cache.get(key)
        if w is None:
            self.begin(font, size)
            w = imgui.calc_text_size(text)[0]
            if len(_width_cache) > _WIDTH_CACHE_CAP:
                _width_cache.clear()
            _width_cache[key] = w
        return w

    def wrapped_metrics(self, font, size: float, text: str, wrap_w: float) -> tuple[float, float]:
        """返回 (换行高度, ImGui 实际字号)，供测量与 DrawList 绘制共用。"""
        self.begin(font, size)
        actual_size = imgui.get_font_size()
        return imgui.calc_text_size(text, False, wrap_w)[1], actual_size

    def actual_size(self, font, size: float) -> float:
        """Return the pixel size ImGui will use after font-scale rounding."""
        self.begin(font, size)
        return imgui.get_font_size()


# ---------------------------------------------------------------------------
# 构建器
# ---------------------------------------------------------------------------


class LayoutBuilder:
    def __init__(self, style: MarkdownStyle, wrap_w: float) -> None:
        self.s = style
        self.wrap = max(60.0, wrap_w)
        self.prims: list = []
        self.links: list[LinkArea] = []
        self.copies: list[CodeCopyArea] = []
        self.y = 0.0
        self._m = _Measurer()
        self._gid = 0
        self._list_depth = 0
        self.cur_col = style.text_col  # 引用块内切换为 quote_col
        self._selection_parts: list[str] = []
        self._selection_length = 0
        self._selection_runs: list[SelectionRun] = []

    # ------------------------------------------------------------------
    def build(self, blocks: list) -> MarkdownLayout:
        try:
            for index, block in enumerate(blocks):
                if index:
                    self.y += self._gap()
                    self._selection_break("\n\n")
                self._block(block, 0.0, self.wrap)
        finally:
            self._m.end()
        prims = self.prims
        # 稳定排序保持同 y 处的绘制次序(底色矩形先于文字)
        prims.sort(key=lambda p: p.y)
        content_width = max((p.x + p.w for p in prims), default=0.0)
        native = self._build_native(prims)
        # Keep lightweight character geometry after native PrimList takes the
        # paint primitives. No text measurement is needed during selection.
        selection = SelectionDocument("".join(self._selection_parts), tuple(self._selection_runs))
        if native is not None:
            # 图元全部交由 C++ 持有, Python 侧不再保留副本
            return MarkdownLayout(self.wrap, self.y, [], [], 0.0, self.links, self.copies, native, selection,
                                  content_width=content_width)
        ys = [p.y for p in prims]
        max_h = max((p.h for p in prims), default=0.0)
        return MarkdownLayout(self.wrap, self.y, prims, ys, max_h, self.links, self.copies, selection=selection,
                              content_width=content_width)

    def _selection_append(self, text: str) -> int:
        start = self._selection_length
        if text:
            self._selection_parts.append(text)
            self._selection_length += len(text)
        return start

    def _selection_break(self, separator: str) -> None:
        if not self._selection_parts:
            return
        # Structural gaps are semantic separators, not visual soft wrapping.
        tail = "".join(self._selection_parts[-2:])
        existing = len(tail) - len(tail.rstrip("\n"))
        self._selection_append(separator[existing:])

    def _selection_run(self, start, text, x, y, height, font, size, width=None) -> None:
        if not text:
            return
        advances = [0.0]
        for character in text:
            # CalcTextSize rounds its final extent to a pixel. Measuring a
            # repeated glyph avoids accumulating that rounding per character,
            # especially when Latin and CJK glyphs share a selection run.
            advance = self._m.width(font, size, character * 128) / 128.0
            advances.append(advances[-1] + advance)
        # Match the exact token-rounded extent used by the paint run.
        if width is not None and advances[-1] > 0.0:
            factor = width / advances[-1]
            advances = [value * factor for value in advances]
        self._selection_runs.append(SelectionRun(
            start, start + len(text), x, y, height, tuple(advances)))

    @staticmethod
    def _build_native(prims: list):
        """图元灌入 slimgui 的 C++ PrimList(旧版 slimgui 无此类则回退 Python 路径)。"""
        native_cls = getattr(imgui, "PrimList", None)
        if native_cls is None:
            return None
        native = native_cls()
        add_text = native.add_text
        add_rect_filled = native.add_rect_filled
        add_rect = native.add_rect
        for p in prims:
            if type(p) is TextPrim:
                add_text(p.x, p.y, p.h, p.font, p.size, p.col, p.text, p.wrap_w, p.link_gid)
            elif p.filled:
                add_rect_filled(p.x, p.y, p.w, p.h, p.col, p.rounding)
            else:
                add_rect(p.x, p.y, p.w, p.h, p.col, p.rounding, p.thickness)
        native.finalize()
        return native

    def _gap(self) -> float:
        return self.s.base_size * 0.5

    # ------------------------------------------------------------------
    def _block(self, block, x0: float, width: float) -> None:
        s = self.s
        if isinstance(block, md.Paragraph):
            self.y += self._spans(block.spans, x0, self.y, width, s.base_size, self.cur_col, s.body_font)
        elif isinstance(block, md.Heading):
            size = s.base_size * _H_SIZES[block.level]
            font = s.heading_font if block.level <= 2 else s.bold_font
            col = self.cur_col if block.level < 6 else s.muted_col
            self.y += s.base_size * 0.2
            self.y += self._spans(block.spans, x0, self.y, width, size, col, font)
            if block.level <= 2:
                self.y += size * 0.25
                self.prims.append(RectPrim(x0, self.y, width, 1.0, s.hr_col))
                self.y += 1.0
        elif isinstance(block, md.CodeBlock):
            self._code_block(block, x0, width)
        elif isinstance(block, md.Quote):
            self._quote(block, x0, width)
        elif isinstance(block, md.ListBlock):
            self._list(block, x0, width)
        elif isinstance(block, md.Table):
            self._table(block, x0, width)
        elif isinstance(block, md.HRule):
            self.y += s.base_size * 0.25
            self.prims.append(RectPrim(x0, self.y, width, 1.5, s.hr_col))
            self.y += 1.5 + s.base_size * 0.25

    # ------------------------------------------------------------------
    def _spans(
        self,
        spans: list[md.Span],
        x0: float,
        y0: float,
        width: float,
        size: float,
        default_col: int,
        default_font,
    ) -> float:
        """混合样式 span 的换行布局。图元写入 self.prims, 返回占用高度。"""
        if not spans:
            return 0.0
        s = self.s
        m = self._m
        width = max(30.0, width)
        line_h = size * s.line_factor
        max_x = x0 + width
        cx = x0
        cy = y0

        # 当前 run (同字体/颜色/行的连续文本, 合并为单个图元)
        rt: list[str] = []
        r_x = x0
        r_w = 0.0
        r_font = default_font
        r_size = size
        r_col = default_col
        r_code = False
        r_gid = -1
        r_url = ""
        r_start = self._selection_length

        prims = self.prims
        links = self.links

        def flush() -> None:
            nonlocal rt, r_w
            if not rt:
                return
            text = "".join(rt)
            if r_code:
                prims.append(
                    RectPrim(r_x - 2.0, cy + line_h * 0.06, r_w + 4.0, line_h * 0.88, s.inline_code_bg, 4.0)
                )
            prims.append(
                TextPrim(r_x, cy + (line_h - r_size) * 0.5, r_w, line_h, r_font, r_size, r_col, text, 0.0, r_gid)
            )
            self._selection_run(r_start, text, r_x, cy, line_h, r_font, r_size, r_w)
            if r_gid >= 0:
                links.append(LinkArea(r_x, cy, r_w, line_h, r_url, r_gid))
            rt = []
            r_w = 0.0

        def newline() -> None:
            nonlocal cx, cy, r_x
            cx = x0
            cy += line_h
            r_x = x0

        prev_link_url: str | None = None
        for span in spans:
            span_start = self._selection_append(span.text)
            flags = span.flags
            code = bool(flags & md.CODE)
            font = default_font
            sz = size
            col = default_col
            gid = -1
            url = ""
            if flags & md.BOLD:
                font = s.bold_font
                if s.strong_col is not None:
                    col = s.strong_col
            if code:
                font = s.mono_font
                sz = size * _CODE_SCALE
                col = s.inline_code_col
            if flags & md.LINK:
                col = s.link_col
                url = span.url
                if url != prev_link_url:
                    self._gid += 1
                gid = self._gid
                prev_link_url = url
            else:
                prev_link_url = None
                if flags & md.ITALIC and not code and not (flags & md.BOLD and s.strong_col is not None):
                    col = s.italic_col

            if font is not r_font or sz != r_size or col != r_col or code != r_code or gid != r_gid:
                flush()
                r_x = cx
                r_font, r_size, r_col, r_code, r_gid, r_url = font, sz, col, code, gid, url

            segment_offset = 0
            for si, seg in enumerate(span.text.split("\n")):
                if si:
                    flush()
                    newline()
                for match in _TOKEN_RE.finditer(seg):
                    tok = match.group(0)
                    token_start = span_start + segment_offset + match.start()
                    w = m.width(font, sz, tok)
                    if cx + w > max_x:
                        if cx > x0:
                            flush()
                            newline()
                            if tok.isspace():
                                continue
                        # 行首仍超宽(长 URL 等无断点 token) → 逐字符硬切
                        while w > width:
                            head, head_w, tok, w = self._hard_split(m, font, sz, tok, width)
                            if not rt:
                                r_start = token_start
                            rt.append(head)
                            token_start += len(head)
                            r_w += head_w
                            cx += head_w
                            if not tok:
                                break
                            flush()
                            newline()
                        if not tok:
                            continue
                    if tok.isspace() and cx == x0 and not rt:
                        continue
                    if not rt:
                        r_start = token_start
                    rt.append(tok)
                    r_w += w
                    cx += w
                segment_offset += len(seg) + 1
        flush()
        return (cy - y0) + (line_h if cx > x0 else 0.0)

    @staticmethod
    def _hard_split(m: _Measurer, font, sz: float, tok: str, width: float):
        """把超宽 token 切成 (头部, 头部宽, 余部, 余部宽), 头部至少 1 字符。"""
        w = 0.0
        for i, ch in enumerate(tok):
            cw = m.width(font, sz, ch)
            if w + cw > width and i:
                rest = tok[i:]
                return tok[:i], w, rest, m.width(font, sz, rest)
            w += cw
        return tok, w, "", 0.0

    # ------------------------------------------------------------------
    def _code_block(self, block: md.CodeBlock, x0: float, width: float) -> None:
        s = self.s
        m = self._m
        base = s.base_size
        pad = base * 0.55
        size = base * _CODE_SCALE
        header_h = base * 1.5
        inner_w = width - pad * 2.0
        text = block.text
        highlighted = False
        if text:
            highlighted = syn.should_highlight(block.language, text)
            if highlighted:
                # 高亮和换行仅发生在布局缓存未命中时；图元回放阶段不再词法分析。
                size = m.actual_size(s.mono_font, size)
                text_h = self._code_text(block.language, text, x0 + pad, self.y + header_h, inner_w, size)
            else:
                # 未知语言和超大块沿用单图元路径，避免高亮带来性能倒退。
                text_h, size = m.wrapped_metrics(s.mono_font, size, text, inner_w)
                self._wrapped_selection(text, x0 + pad, self.y + header_h, inner_w,
                                        s.mono_font, size)
        else:
            text_h = 0.0
        block_h = header_h + (text_h + pad if text else pad * 0.4)

        self.prims.append(RectPrim(x0, self.y, width, block_h, s.code_bg, s.rounding))
        self.prims.append(RectPrim(x0, self.y, width, block_h, s.code_border, s.rounding, False, 1.0))
        if block.language:
            lang_size = base * 0.75
            self.prims.append(
                TextPrim(
                    x0 + pad,
                    self.y + (header_h - lang_size) * 0.5,
                    0.0,
                    header_h,
                    s.mono_font,
                    lang_size,
                    s.muted_col,
                    block.language,
                )
            )
        # 复制按钮: 布局期测好两种状态的标签宽度, 绘制期零测量
        label_size = base * 0.75
        label_normal = _T("Copy")
        label_done = _T("Copied")
        w_normal = m.width(s.body_font, label_size, label_normal)
        w_done = m.width(s.body_font, label_size, label_done)
        btn_w = max(w_normal, w_done) + base * 0.8
        btn_h = base * 1.1
        self.copies.append(
            CodeCopyArea(
                x0 + width - btn_w - pad * 0.5,
                self.y + (header_h - btn_h) * 0.5,
                btn_w,
                btn_h,
                text,
                label_normal,
                w_normal,
                label_done,
                w_done,
                label_size,
            )
        )
        if text and not highlighted:
            self.prims.append(
                TextPrim(x0 + pad, self.y + header_h, inner_w, text_h, s.mono_font, size, s.code_col, text, inner_w)
            )
        self.y += block_h

    def _wrapped_selection(self, text, x0, y0, width, font, size) -> None:
        """Retain selection for the unchanged native wrapped-code paint path.

        SlimGUI exposes no font wrap-position query. Mirror Dear ImGui's word
        and punctuation boundaries at layout time; repeated-glyph measurement
        avoids CalcTextSize's per-call pixel rounding in the wrap decision.
        """
        source_start = self._selection_append(text)
        glyph_widths = {ch: self._m.width(font, size, ch * 128) / 128.0
                        for ch in set(text) if ch not in "\n\r"}
        count = len(text)
        begin, cy = 0, y0
        while begin < count:
            index = begin
            line_w = word_w = blank_w = 0.0
            word_end, previous_end = begin, None
            inside_word = True
            while index < count:
                ch = text[index]
                if ch == "\n":
                    break
                if ch == "\r":
                    index += 1
                    continue
                char_w = glyph_widths[ch]
                if ch in " \t\u3000":
                    if inside_word:
                        line_w += blank_w
                        blank_w = 0.0
                        word_end = index
                    blank_w += char_w
                    inside_word = False
                else:
                    word_w += char_w
                    if inside_word:
                        word_end = index + 1
                    else:
                        previous_end = word_end
                        line_w += word_w + blank_w
                        word_w = blank_w = 0.0
                    inside_word = ch not in '.,;!?"\u3001\u3002'
                if line_w + word_w > width:
                    if word_w < width:
                        index = previous_end if previous_end is not None else word_end
                    if index == begin:
                        index += 1
                    break
                index += 1
            value = text[begin:index]
            self._selection_run(source_start + begin, value, x0, cy, size,
                                font, size, sum(glyph_widths.get(ch, 0.0) for ch in value))
            begin = index
            while begin < count and text[begin] in " \t":
                begin += 1
            if begin < count and text[begin] == "\n":
                begin += 1
            cy += size

    def _code_text(self, language: str, text: str, x0: float, y0: float, width: float, size: float) -> float:
        """Lay out highlighted code runs and return their total height."""
        s = self.s
        m = self._m
        font = s.mono_font
        width = max(20.0, width)
        max_x = x0 + width
        line_h = size
        cx = x0
        cy = y0
        line_count = 1

        run: list[str] = []
        run_x = x0
        run_w = 0.0
        run_col = s.code_col
        source_offset = self._selection_append(text)
        run_start = source_offset

        def flush() -> None:
            nonlocal run, run_w
            if run:
                self.prims.append(
                    TextPrim(run_x, cy, run_w, line_h, font, size, run_col, "".join(run))
                )
                self._selection_run(run_start, "".join(run), run_x, cy, line_h, font, size, run_w)
                run = []
                run_w = 0.0

        def newline() -> None:
            nonlocal cx, cy, line_count, run_x
            flush()
            cx = x0
            cy += line_h
            line_count += 1
            run_x = x0

        def emit(value: str, token_kind: int, value_w: float, value_start: int) -> None:
            nonlocal cx, run_x, run_w, run_col, run_start
            col = s.syntax_cols[token_kind]
            if run and col != run_col:
                flush()
            if not run:
                run_x = cx
                run_col = col
                run_start = value_start
            run.append(value)
            run_w += value_w
            cx += value_w

        for unit_kind, fragments in _code_units(syn.highlight_code(language, text)):
            if unit_kind == "newline":
                newline()
                source_offset += 1
                continue

            measured = [(value, kind, m.width(font, size, value)) for value, kind in fragments]
            unit_w = sum(item[2] for item in measured)
            if unit_kind == "word" and cx > x0 and cx + unit_w > max_x:
                newline()
            elif unit_kind == "space" and cx > x0 and cx + unit_w > max_x:
                # Soft wrapping consumes the separator instead of indenting the next line.
                newline()
                source_offset += sum(len(item[0]) for item in measured)
                continue

            for value, token_kind, value_w in measured:
                value_start = source_offset
                source_offset += len(value)
                while value:
                    available = max_x - cx
                    if value_w <= available:
                        emit(value, token_kind, value_w, value_start)
                        break
                    if cx > x0:
                        newline()
                        continue
                    # A single syntax fragment is wider than the entire block.
                    head, head_w, value, value_w = self._hard_split(m, font, size, value, width)
                    emit(head, token_kind, head_w, value_start)
                    value_start += len(head)
                    if value:
                        newline()

        flush()
        return line_count * line_h

    # ------------------------------------------------------------------
    def _quote(self, block: md.Quote, x0: float, width: float) -> None:
        s = self.s
        indent = s.base_size * 0.8
        start_index = len(self.prims)
        y_start = self.y
        prev_col = self.cur_col
        self.cur_col = s.quote_col
        try:
            for i, child in enumerate(block.children):
                if i:
                    self.y += self._gap()
                    self._selection_break("\n\n")
                self._block(child, x0 + indent, width - indent)
        finally:
            self.cur_col = prev_col
        self.prims.insert(start_index, RectPrim(x0, y_start, 3.0, max(1.0, self.y - y_start), s.quote_bar, 1.5))

    # ------------------------------------------------------------------
    def _list(self, block: md.ListBlock, x0: float, width: float) -> None:
        if not block.items:
            return
        s = self.s
        m = self._m
        base = s.base_size
        if block.ordered:
            labels = [f"{block.start + i}." for i in range(len(block.items))]
        else:
            labels = [_BULLETS[self._list_depth % len(_BULLETS)]] * len(block.items)
        pre_w = max(m.width(s.body_font, base, t) for t in labels) + base * 0.45
        line_h = base * s.line_factor
        for i, (item, label) in enumerate(zip(block.items, labels)):
            if i:
                self.y += base * 0.2
                self._selection_break("\n")
            label_start = self._selection_append(label + " ")
            self._selection_run(label_start, label, x0, self.y, line_h,
                                s.body_font, base, m.width(s.body_font, base, label))
            self.prims.append(
                TextPrim(x0, self.y + (line_h - base) * 0.5, pre_w, line_h, s.body_font, base, self.cur_col, label)
            )
            h = self._spans(item.spans, x0 + pre_w, self.y, width - pre_w, base, self.cur_col, s.body_font)
            self.y += max(h, line_h)
            self._list_depth += 1
            try:
                for child in item.children:
                    self._selection_break("\n")
                    self._block(child, x0 + pre_w, width - pre_w)
            finally:
                self._list_depth -= 1

    # ------------------------------------------------------------------
    def _table(self, block: md.Table, x0: float, width: float) -> None:
        s = self.s
        m = self._m
        base = s.base_size
        pad = base * 0.45
        ncols = len(block.header)
        if ncols == 0:
            return

        def unwrapped_width(spans: list[md.Span], default_font) -> float:
            """按 _spans 的实际 token/字体规则测量最长显式行。"""
            line_w = 0.0
            max_w = 0.0
            for sp in spans:
                font = default_font
                sz = base
                if sp.flags & md.BOLD:
                    font = s.bold_font
                if sp.flags & md.CODE:
                    font = s.mono_font
                    sz = base * _CODE_SCALE
                for si, seg in enumerate(sp.text.split("\n")):
                    if si:
                        max_w = max(max_w, line_w)
                        line_w = 0.0
                    for tok in _TOKEN_RE.findall(seg):
                        if tok.isspace() and line_w == 0.0:
                            continue
                        line_w += m.width(font, sz, tok)
            return max(max_w, line_w)

        def natural_widths(cells: list[list[md.Span]], default_font) -> list[float]:
            widths = []
            for spans in cells[:ncols]:
                widths.append(unwrapped_width(spans, default_font))
            return widths

        # 表头实际以粗体绘制，必须使用相同字体测量，否则会低估列宽。
        nat = natural_widths(block.header, s.bold_font)
        nat += [base] * (ncols - len(nat))
        for row in block.rows:
            for j, w in enumerate(natural_widths(row, s.body_font)):
                nat[j] = max(nat[j], w)
        col_ws = [w + pad * 2.0 for w in nat]
        total = sum(col_ws)
        if total < width:
            # Markdown 表格占满内容区；按自然宽度比例分配剩余空间。
            scale = width / total
            col_ws = [w * scale for w in col_ws]
        elif total > width:
            min_w = base * 2.5
            col_ws = [max(min_w, w * width / total) for w in col_ws]
            over = sum(col_ws)
            if over > width:  # 保底导致仍超宽 → 再整体压一次
                col_ws = [w * width / over for w in col_ws]

        # 浮点缩放可能留下极小误差，让末列吸收它以确保右边框贴齐。
        col_ws[-1] += width - sum(col_ws)
        table_w = width
        y_top = self.y
        line_h = base * s.line_factor
        all_rows = [(block.header, True)] + [(r, False) for r in block.rows]
        for row_index, (cells, is_header) in enumerate(all_rows):
            if row_index:
                self._selection_break("\n")
            bg_index = len(self.prims)
            y_row = self.y
            h_max = line_h
            cx = x0
            for j in range(ncols):
                if j:
                    self._selection_append("\t")
                spans = cells[j] if j < len(cells) else []
                font = s.bold_font if is_header else s.body_font
                h = self._spans(spans, cx + pad, y_row + pad, col_ws[j] - pad * 2.0, base, self.cur_col, font)
                h_max = max(h_max, h)
                cx += col_ws[j]
            row_h = h_max + pad * 2.0
            if is_header:
                self.prims.insert(bg_index, RectPrim(x0, y_row, table_w, row_h, s.table_header_bg))
            self.y = y_row + row_h
            self.prims.append(RectPrim(x0, self.y, table_w, 1.0, s.table_border))
        # 顶边 + 竖线
        self.prims.append(RectPrim(x0, y_top, table_w, 1.0, s.table_border))
        table_h = self.y - y_top
        cx = x0
        for w in col_ws:
            self.prims.append(RectPrim(cx, y_top, 1.0, table_h, s.table_border))
            cx += w
        self.prims.append(RectPrim(x0 + table_w - 1.0, y_top, 1.0, table_h, s.table_border))
        self.y += 1.0
