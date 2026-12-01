"""Markdown 轻量解析器: 纯 Python、零 imgui 依赖, 输出 AST 供布局层使用。

设计目标:
  - 解析只在文本变化时发生(上层缓存), 不追求 CommonMark 完备;
  - 对流式输出容错: 未闭合的代码围栏/粗体等标记不抛错、按合理方式降级;
  - 覆盖: 标题/段落/粗斜体/行内代码/链接/列表/引用/代码块/分隔线/表格。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# span 样式位
BOLD = 1
ITALIC = 2
CODE = 4
LINK = 8


@dataclass(slots=True)
class Span:
    text: str
    flags: int = 0
    url: str = ""


@dataclass(slots=True)
class Heading:
    level: int
    spans: list[Span]


@dataclass(slots=True)
class Paragraph:
    spans: list[Span]


@dataclass(slots=True)
class CodeBlock:
    language: str
    text: str


@dataclass(slots=True)
class Quote:
    children: list


@dataclass(slots=True)
class ListItem:
    spans: list[Span]
    children: list = field(default_factory=list)


@dataclass(slots=True)
class ListBlock:
    ordered: bool
    start: int
    items: list[ListItem] = field(default_factory=list)


@dataclass(slots=True)
class Table:
    aligns: list[str]  # left / center / right (布局层目前统一左对齐)
    header: list[list[Span]]
    rows: list[list[list[Span]]]


@dataclass(slots=True)
class HRule:
    pass


Block = Heading | Paragraph | CodeBlock | Quote | ListBlock | Table | HRule


# ---------------------------------------------------------------------------
# 行内解析
# ---------------------------------------------------------------------------

# 反斜杠转义: 被转义字符映射到私有区(U+E100+码位)避免参与标记配对, span 生成后还原
_ESC_RE = re.compile(r"\\([\\`*_\[\]()#+\-.!~<>|])")
_RESTORE_RE = re.compile("[\ue100-\ue17f]")

_INLINE_RE = re.compile(
    r"(?P<code>`+)(?P<code_t>.+?)(?P=code)"
    r"|\[(?P<link_t>[^\]]*)\]\("
    r"|(?P<bold>\*\*|__)(?P<bold_t>.+?)(?P=bold)"
    r"|\*(?P<it1>[^\s*](?:[^*]*?[^\s*])?)\*"
    r"|(?<![0-9A-Za-z_])_(?P<it2>[^\s_](?:[^_]*?[^\s_])?)_(?![0-9A-Za-z_])"
    r"|(?P<auto>https?://[^\s<>\"'\u2e80-\u9fff]+)",
    re.S,
)

_AUTO_TRIM = ".,;:!?)]}>\"'"


def _escape(text: str) -> str:
    return _ESC_RE.sub(lambda m: chr(0xE100 + ord(m.group(1))), text)


def _restore(text: str, keep_backslash: bool = False) -> str:
    prefix = "\\" if keep_backslash else ""
    return _RESTORE_RE.sub(lambda m: prefix + chr(ord(m.group(0)) - 0xE100), text)


def _plain(text: str, flags: int, url: str, out: list[Span]) -> None:
    text = _restore(text)
    if text:
        out.append(Span(text, flags, url))


def _windows_backslash_target(text: str) -> bool:
    # The shared Markdown escape pass may already have protected the first
    # separator (C:\\.hidden or C:\\_dir). Inspect its original
    # spelling, while keeping forward-slash URLs on normal Markdown escaping.
    prefix = _restore(text[:4], keep_backslash=True)
    return (len(prefix) >= 3 and prefix[0].isascii() and prefix[0].isalpha()
            and prefix[1:3] == ":\\")


def _link_target(text: str, start: int) -> tuple[str, int] | None:
    """Read a complete destination, including generated local-file paths.

    A single regular expression stops at the first parenthesis in filenames
    such as ``render (1).png``.  Scan balanced parentheses instead, and accept
    angle-delimited destinations for paths containing spaces.  Incomplete
    streamed links remain ordinary text until their closing delimiter arrives.
    """
    i = start
    while i < len(text) and text[i] in " \t":
        i += 1
    if i >= len(text):
        return None
    if text[i] == "<":
        end = text.find(">", i + 1)
        if end < 0 or "\n" in text[i:end] or "\r" in text[i:end]:
            return None
        target = text[i + 1:end]
        rest = end + 1
        while rest < len(text) and text[rest] in " \t":
            rest += 1
        if rest >= len(text) or text[rest] != ")" or not target:
            return None
        return target, rest + 1
    native_windows = _windows_backslash_target(text[i:i + 4])
    depth = 0
    for end in range(i, len(text)):
        char = text[end]
        if native_windows and "\ue100" <= char <= "\ue17f":
            # In a native path, \\(folder) starts a directory named (folder).
            # Its protected opening parenthesis still participates in balancing.
            char = chr(ord(char) - 0xE100)
        if char in "\r\n":
            return None
        if char == "(":
            depth += 1
        elif char == ")":
            if depth:
                depth -= 1
                continue
            target = text[i:end].strip()
            return (target, end + 1) if target else None
    return None


def _scan(text: str, flags: int, url: str, out: list[Span]) -> None:
    pos = 0
    while (m := _INLINE_RE.search(text, pos)) is not None:
        if m.start() > pos:
            _plain(text[pos : m.start()], flags, url, out)
        next_pos = m.end()
        if m.group("code_t") is not None:
            # 行内代码不参与嵌套解析, 转义原样保留反斜杠
            out.append(Span(_restore(m.group("code_t").strip(), True), flags | CODE, url))
        elif m.group("link_t") is not None:
            target = _link_target(text, next_pos)
            if target is None:
                _plain(m.group(0), flags, url, out)
            else:
                raw_url, next_pos = target
                u = _restore(raw_url, keep_backslash=_windows_backslash_target(raw_url))
                _scan(m.group("link_t") or u, flags | LINK, u, out)
        elif m.group("bold_t") is not None:
            _scan(m.group("bold_t"), flags | BOLD, url, out)
        elif m.group("it1") is not None:
            _scan(m.group("it1"), flags | ITALIC, url, out)
        elif m.group("it2") is not None:
            _scan(m.group("it2"), flags | ITALIC, url, out)
        else:  # 裸 URL 自动链接
            raw = m.group("auto")
            trimmed = raw.rstrip(_AUTO_TRIM)
            if trimmed:
                out.append(Span(trimmed, flags | LINK, trimmed))
            if len(trimmed) < len(raw):
                _plain(raw[len(trimmed) :], flags, url, out)
        pos = next_pos
    if pos < len(text):
        _plain(text[pos:], flags, url, out)


def parse_inline(text: str) -> list[Span]:
    out: list[Span] = []
    _scan(_escape(text), 0, "", out)
    return out


# ---------------------------------------------------------------------------
# 块级解析
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})\s*(.*)$")
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_HR_RE = re.compile(r"^ {0,3}([-*_])( *\1){2,}\s*$")
_QUOTE_RE = re.compile(r"^ {0,3}> ?(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)(\d{1,9})[.)]\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


def _match_item(line: str) -> tuple[int, bool, int, str] | None:
    """匹配列表项 → (缩进, 有序?, 序号, 文本); 非列表项返回 None。"""
    if _HR_RE.match(line):
        return None
    m = _BULLET_RE.match(line)
    if m:
        return len(m.group(1)), False, 1, m.group(2)
    m = _ORDERED_RE.match(line)
    if m:
        return len(m.group(1)), True, int(m.group(2)), m.group(3)
    return None


def _split_row(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def _cell_align(sep: str) -> str:
    left = sep.startswith(":")
    right = sep.endswith(":")
    if left and right:
        return "center"
    if right:
        return "right"
    return "left"


def _parse_list(lines: list[str], i: int) -> tuple[ListBlock, int]:
    """收集属于该列表的所有连续行, 再按缩进递归构建。"""
    n = len(lines)
    raw: list[str] = []
    while i < n:
        line = lines[i]
        if not line.strip():
            # 空行: 仅当紧跟另一列表项时列表继续
            if i + 1 < n and _match_item(lines[i + 1]) is not None:
                raw.append(line)
                i += 1
                continue
            break
        if _match_item(line) is None:
            # 有缩进的普通行视为上一项的续行
            if raw and (len(line) - len(line.lstrip())) >= 2:
                raw.append(line)
                i += 1
                continue
            break
        raw.append(line)
        i += 1
    return _build_list(raw), i


def _build_list(raw: list[str]) -> ListBlock:
    # 以本批次最浅缩进为当前层, 更深的行归属上一项(续行或子列表)
    items_src: list[tuple[tuple[int, bool, int, str], list[str]]] = []
    base: int | None = None
    cur: tuple[tuple[int, bool, int, str], list[str]] | None = None
    for line in raw:
        info = _match_item(line)
        if info is not None:
            if base is None:
                base = info[0]
            if info[0] <= base + 1:
                cur = (info, [])
                items_src.append(cur)
                continue
        if cur is not None:
            cur[1].append(line)

    if not items_src:
        return ListBlock(False, 1)
    first = items_src[0][0]
    block = ListBlock(first[1], first[2])
    for (_indent, _ordered, _num, text), extra in items_src:
        cont = [text]
        child_lines: list[str] = []
        for line in extra:
            if child_lines or _match_item(line) is not None:
                child_lines.append(line)
            elif line.strip():
                cont.append(line.strip())
        item = ListItem(parse_inline("\n".join(cont)))
        if child_lines:
            item.children.append(_build_list(child_lines))
        block.items.append(item)
    return block


def _parse_blocks(lines: list[str]) -> list[Block]:
    blocks: list[Block] = []
    para: list[str] = []
    i, n = 0, len(lines)

    def flush_para() -> None:
        if para:
            spans = parse_inline("\n".join(para))
            if spans:
                blocks.append(Paragraph(spans))
            para.clear()

    while i < n:
        line = lines[i]
        strip = line.strip()
        if not strip:
            flush_para()
            i += 1
            continue

        m = _FENCE_RE.match(line)
        if m:
            flush_para()
            fence, lang = m.group(1), m.group(2).strip()
            body: list[str] = []
            i += 1
            while i < n:
                cm = _FENCE_RE.match(lines[i])
                if (
                    cm
                    and cm.group(1)[0] == fence[0]
                    and len(cm.group(1)) >= len(fence)
                    and not cm.group(2).strip()
                ):
                    i += 1
                    break
                body.append(lines[i])
                i += 1
            blocks.append(CodeBlock(lang, "\n".join(body)))
            continue

        m = _HEADING_RE.match(line)
        if m:
            flush_para()
            blocks.append(Heading(len(m.group(1)), parse_inline(m.group(2))))
            i += 1
            continue

        if _HR_RE.match(line):
            flush_para()
            blocks.append(HRule())
            i += 1
            continue

        if _QUOTE_RE.match(line):
            flush_para()
            inner: list[str] = []
            while i < n:
                qm = _QUOTE_RE.match(lines[i])
                if qm is None:
                    break
                inner.append(qm.group(1))
                i += 1
            blocks.append(Quote(_parse_blocks(inner)))
            continue

        if _match_item(line) is not None:
            flush_para()
            lst, i = _parse_list(lines, i)
            blocks.append(lst)
            continue

        if "|" in strip and i + 1 < n and "-" in lines[i + 1] and _TABLE_SEP_RE.match(lines[i + 1]):
            header = _split_row(strip)
            seps = _split_row(lines[i + 1].strip())
            if header and len(seps) == len(header):
                flush_para()
                aligns = [_cell_align(c) for c in seps]
                rows: list[list[list[Span]]] = []
                i += 2
                while i < n and "|" in lines[i] and lines[i].strip():
                    cells = _split_row(lines[i].strip())
                    cells += [""] * (len(header) - len(cells))
                    rows.append([parse_inline(c) for c in cells[: len(header)]])
                    i += 1
                blocks.append(Table(aligns, [parse_inline(c) for c in header], rows))
                continue

        para.append(strip)
        i += 1

    flush_para()
    return blocks


def parse_markdown(text: str) -> list[Block]:
    lines = text.replace("\r\n", "\n").replace("\t", "    ").split("\n")
    return _parse_blocks(lines)
