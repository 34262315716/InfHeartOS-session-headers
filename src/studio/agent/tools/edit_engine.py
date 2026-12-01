"""编辑容错引擎: OpenCode edit 多级替换链的 Python 移植 (纯字符串逻辑, 无 IO).

供 file_tools 的 edit_file 工具调用; 模块自身不依赖 bpy / 第三方库,
可在任意后台线程安全使用.

匹配链 (按序尝试, 任一 replacer 的候选命中且唯一即执行替换):

1. simple_replacer                  原样精确匹配
2. line_trimmed_replacer            逐行 strip 后比较, 容忍缩进与行尾空白差异
3. block_anchor_replacer            首末行锚点 + 中间行 Levenshtein 相似度评分
4. whitespace_normalized_replacer   空白折叠为单空格后比较 (整行/行内子串/多行块)
5. indentation_flexible_replacer    去除公共最小缩进后比较
6. escape_normalized_replacer       纠正模型输出中的过度转义 (\\n, \\t, \\" 等)
7. trimmed_boundary_replacer        old_string 两端空白裁剪后匹配
8. context_aware_replacer           首末行锚点 + 中间非空行 >= 50% 相等, 只取第一处
9. multi_occurrence_replacer        replace_all 场景逐个产出精确匹配

编排规则见 ``replace``; 防呆规则见 ``is_disproportionate_match``.
所有失败路径抛 ``ValueError``, 消息面向模型编写 (指导其如何修正参数).
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Generator

__all__ = [
    "BLOCK_ANCHOR_SIMILARITY_THRESHOLD",
    "CONTEXT_AWARE_MATCH_RATIO",
    "DIFF_MAX_CHARS",
    "REPLACERS",
    "convert_to_line_ending",
    "detect_line_ending",
    "is_disproportionate_match",
    "levenshtein",
    "make_unified_diff",
    "normalize_line_endings",
    "replace",
]

#: 生成的 unified diff 最大字符数 (含截断提示)
DIFF_MAX_CHARS = 4000

#: block_anchor_replacer 的中间行平均相似度阈值 (单候选与多候选一致)
BLOCK_ANCHOR_SIMILARITY_THRESHOLD = 0.65

#: context_aware_replacer 的中间非空行命中率阈值
CONTEXT_AWARE_MATCH_RATIO = 0.5

Replacer = Callable[[str, str], Generator[str, None, None]]

_NOT_FOUND_MESSAGE = (
    "Could not find oldString in the file content. It must match the current file "
    "exactly, including indentation, whitespace and line breaks. Read the file "
    "again and copy the exact text you want to replace."
)
_MULTIPLE_MATCHES_MESSAGE = (
    "Found multiple matches for oldString. Provide more surrounding context "
    "(extra unchanged lines before and after the target) so the match is unique, "
    "or set replace_all=true to replace every occurrence."
)
_DISPROPORTIONATE_MESSAGE = (
    "oldString fuzzily matched a block much larger than the text you provided, so "
    "the edit was refused to avoid deleting unrelated code. Read the file again "
    "and provide the complete oldString covering every line you intend to replace."
)


def levenshtein(a: str, b: str) -> int:
    """经典 Levenshtein 编辑距离 (双行滚动 DP)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for row, char_a in enumerate(a, start=1):
        current = [row]
        for column, char_b in enumerate(b, start=1):
            cost = 0 if char_a == char_b else 1
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def _pop_trailing_empty_line(lines: list[str]) -> list[str]:
    """old_string 以换行结尾时, split 会产生一个尾随空行, 匹配时剔除."""
    if lines and lines[-1] == "":
        return lines[:-1]
    return lines


def _block_text(lines: list[str], start: int, end: int) -> str:
    """取 lines[start:end+1] 拼回的精确块 (等价于原文对应子串, 不含结尾换行)."""
    return "\n".join(lines[start : end + 1])


# ---------------------------------------------------------------------------
# Replacer 生成器链
# ---------------------------------------------------------------------------


def simple_replacer(content: str, find: str) -> Generator[str, None, None]:
    """级别 1: 原样精确匹配."""
    yield find


def line_trimmed_replacer(content: str, find: str) -> Generator[str, None, None]:
    """级别 2: 按行滑窗, 每行 strip 后逐行相等则命中, 产出原文中的精确块."""
    original_lines = content.split("\n")
    search_lines = _pop_trailing_empty_line(find.split("\n"))
    if not search_lines:
        return
    trimmed_search = [line.strip() for line in search_lines]
    window = len(search_lines)
    for start in range(len(original_lines) - window + 1):
        if all(
            original_lines[start + offset].strip() == trimmed_search[offset]
            for offset in range(window)
        ):
            yield _block_text(original_lines, start, start + window - 1)


def block_anchor_replacer(content: str, find: str) -> Generator[str, None, None]:
    """级别 3: 首末行 strip 相等作锚点收集候选块, 中间行按相似度打分.

    候选块行数与 old 行数之差必须 <= max(1, floor(old行数 * 0.25));
    单候选也要求相似度 >= 0.65, 多候选取最高分且 >= 0.65.
    """
    original_lines = content.split("\n")
    search_lines = _pop_trailing_empty_line(find.split("\n"))
    if len(search_lines) < 3:
        return
    first_anchor = search_lines[0].strip()
    last_anchor = search_lines[-1].strip()
    search_size = len(search_lines)
    max_size_diff = max(1, search_size // 4)

    candidates: list[tuple[int, int]] = []
    for start in range(len(original_lines)):
        if original_lines[start].strip() != first_anchor:
            continue
        # 尺寸过滤天然限定了扫描窗口: 块行数 <= search_size + max_size_diff
        last_possible = min(
            len(original_lines) - 1, start + search_size + max_size_diff - 1
        )
        for end in range(start + 2, last_possible + 1):
            if original_lines[end].strip() != last_anchor:
                continue
            if abs((end - start + 1) - search_size) <= max_size_diff:
                candidates.append((start, end))
    if not candidates:
        return

    def block_similarity(start: int, end: int) -> float:
        lines_to_check = min(search_size - 2, (end - start + 1) - 2)
        if lines_to_check <= 0:
            return 1.0
        total = 0.0
        for offset in range(1, lines_to_check + 1):
            original_line = original_lines[start + offset].strip()
            search_line = search_lines[offset].strip()
            longest = max(len(original_line), len(search_line))
            if longest == 0:
                # 两侧都是空白行, 视为完全相同 (OpenCode 直接跳过会低估相似度)
                total += 1.0
                continue
            total += 1.0 - levenshtein(original_line, search_line) / longest
        return total / lines_to_check

    best: tuple[int, int] | None = None
    best_score = -1.0
    for start, end in candidates:
        score = block_similarity(start, end)
        if score > best_score:
            best_score = score
            best = (start, end)
    if best is not None and best_score >= BLOCK_ANCHOR_SIMILARITY_THRESHOLD:
        yield _block_text(original_lines, best[0], best[1])


_WHITESPACE_RUN = re.compile(r"\s+")


def _collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RUN.sub(" ", text).strip()


def whitespace_normalized_replacer(
    content: str, find: str
) -> Generator[str, None, None]:
    """级别 4: 空白折叠为单空格后比较.

    依次尝试: 整行相等; 行内子串 (old 按空白切词转义后拼 \\s+ 正则回找原串);
    多行块整体折叠比较.
    """
    normalized_find = _collapse_whitespace(find)
    if not normalized_find:
        return
    lines = content.split("\n")
    words = find.split()
    inline_pattern = (
        re.compile(r"\s+".join(re.escape(word) for word in words)) if words else None
    )
    for line in lines:
        if _collapse_whitespace(line) == normalized_find:
            yield line
        elif inline_pattern is not None and normalized_find in _collapse_whitespace(
            line
        ):
            matched = inline_pattern.search(line)
            if matched:
                yield matched.group(0)

    find_lines = find.split("\n")
    if len(find_lines) > 1:
        for start in range(len(lines) - len(find_lines) + 1):
            block = _block_text(lines, start, start + len(find_lines) - 1)
            if _collapse_whitespace(block) == normalized_find:
                yield block


def _remove_common_indentation(text: str) -> str:
    lines = text.split("\n")
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return text
    min_indent = min(len(line) - len(line.lstrip()) for line in non_empty)
    if min_indent == 0:
        return text
    return "\n".join(
        line if not line.strip() else line[min_indent:] for line in lines
    )


def indentation_flexible_replacer(
    content: str, find: str
) -> Generator[str, None, None]:
    """级别 5: 去除公共最小缩进后逐块比较 (保留块内相对缩进)."""
    normalized_find = _remove_common_indentation(find)
    content_lines = content.split("\n")
    window = len(find.split("\n"))
    for start in range(len(content_lines) - window + 1):
        block = _block_text(content_lines, start, start + window - 1)
        if _remove_common_indentation(block) == normalized_find:
            yield block


_ESCAPE_PATTERN = re.compile(r"\\(n|t|r|'|\"|`|\\|\n|\$)")
_ESCAPE_MAP = {"n": "\n", "t": "\t", "r": "\r", "\n": "\n"}


def _unescape_string(text: str) -> str:
    """反转义 \\n \\t \\r \\' \\" 反引号 \\\\ \\$ (其余序列原样保留)."""
    return _ESCAPE_PATTERN.sub(
        lambda match: _ESCAPE_MAP.get(match.group(1), match.group(1)), text
    )


def escape_normalized_replacer(content: str, find: str) -> Generator[str, None, None]:
    """级别 6: 处理过度转义. old 反转义后直接查找; 原文块反转义后比较."""
    unescaped_find = _unescape_string(find)
    if unescaped_find in content:
        yield unescaped_find
    lines = content.split("\n")
    find_lines = unescaped_find.split("\n")
    if len(find_lines) > len(lines):
        return
    for start in range(len(lines) - len(find_lines) + 1):
        block = _block_text(lines, start, start + len(find_lines) - 1)
        if block != unescaped_find and _unescape_string(block) == unescaped_find:
            yield block


def trimmed_boundary_replacer(content: str, find: str) -> Generator[str, None, None]:
    """级别 7: old.strip() 后直接查找; 同行数原文块 strip 后比较."""
    trimmed_find = find.strip()
    if not trimmed_find:
        return
    if trimmed_find != find and trimmed_find in content:
        yield trimmed_find
    lines = content.split("\n")
    window = len(find.split("\n"))
    if window > len(lines):
        return
    for start in range(len(lines) - window + 1):
        block = _block_text(lines, start, start + window - 1)
        if block != trimmed_find and block.strip() == trimmed_find:
            yield block


def context_aware_replacer(content: str, find: str) -> Generator[str, None, None]:
    """级别 8: 首末行锚点 + 中间非空行 >= 50% 相等即命中, 只取第一处.

    对每个首锚点只检查最近的一个末锚点候选块; 不达标则换下一个首锚点.
    """
    search_lines = _pop_trailing_empty_line(find.split("\n"))
    if len(search_lines) < 3:
        return
    content_lines = content.split("\n")
    first_anchor = search_lines[0].strip()
    last_anchor = search_lines[-1].strip()
    middle_search = [line.strip() for line in search_lines[1:-1] if line.strip()]

    for start in range(len(content_lines)):
        if content_lines[start].strip() != first_anchor:
            continue
        for end in range(start + 2, len(content_lines)):
            if content_lines[end].strip() != last_anchor:
                continue
            if middle_search:
                block_middle = [
                    line.strip() for line in content_lines[start + 1 : end]
                ]
                matched = sum(1 for line in middle_search if line in block_middle)
                ratio = matched / len(middle_search)
            else:
                ratio = 1.0
            if ratio >= CONTEXT_AWARE_MATCH_RATIO:
                yield _block_text(content_lines, start, end)
                return
            break


def multi_occurrence_replacer(content: str, find: str) -> Generator[str, None, None]:
    """级别 9: 供 replace_all 使用, 对每个精确出现各产出一次."""
    if not find:
        return
    position = 0
    while True:
        index = content.find(find, position)
        if index == -1:
            return
        yield find
        position = index + len(find)


REPLACERS: tuple[Replacer, ...] = (
    simple_replacer,
    line_trimmed_replacer,
    block_anchor_replacer,
    whitespace_normalized_replacer,
    indentation_flexible_replacer,
    escape_normalized_replacer,
    trimmed_boundary_replacer,
    context_aware_replacer,
    multi_occurrence_replacer,
)


# ---------------------------------------------------------------------------
# 编排与防呆
# ---------------------------------------------------------------------------


def is_disproportionate_match(search: str, old_string: str) -> bool:
    """防呆: 模糊命中的块是否明显大于模型提供的 old_string.

    行数规则: search 行数 >= max(old 行数 + 3, old 行数 * 2);
    长度规则 (old 多于 1 行时): len(search.strip()) >
    max(len(old.strip()) + 500, len(old.strip()) * 4).
    行数按 "\\n" 分割计数.
    """
    search_line_count = search.count("\n") + 1
    old_line_count = old_string.count("\n") + 1
    if search_line_count >= max(old_line_count + 3, old_line_count * 2):
        return True
    if old_line_count > 1:
        search_length = len(search.strip())
        old_length = len(old_string.strip())
        if search_length > max(old_length + 500, old_length * 4):
            return True
    return False


def replace(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
) -> str:
    """按容错链替换 content 中的 old_string, 失败抛 ValueError.

    编排: 对每个 replacer 的每个候选 search, 在 content 中真实存在才算命中;
    replace_all 直接全量替换该候选; 否则要求候选在原文中唯一 (首末出现位置
    一致), 不唯一则继续尝试下一候选/下一 replacer. 执行替换前先做
    ``is_disproportionate_match`` 防呆, 不成比例的命中直接拒绝.
    """
    if old_string == new_string:
        raise ValueError(
            "oldString and newString are identical. They must be different; "
            "re-check the edit you intended to make."
        )
    if old_string == "":
        raise ValueError(
            "oldString is empty. To create a new file, use the write_file tool "
            "instead."
        )

    found_any = False
    for replacer in REPLACERS:
        for search in replacer(content, old_string):
            if not search:
                continue
            index = content.find(search)
            if index == -1:
                continue
            found_any = True
            if replace_all:
                if is_disproportionate_match(search, old_string):
                    raise ValueError(_DISPROPORTIONATE_MESSAGE)
                return content.replace(search, new_string)
            if index != content.rfind(search):
                continue  # 命中不唯一, 尝试下一候选
            if is_disproportionate_match(search, old_string):
                raise ValueError(_DISPROPORTIONATE_MESSAGE)
            return content[:index] + new_string + content[index + len(search) :]

    raise ValueError(_MULTIPLE_MATCHES_MESSAGE if found_any else _NOT_FOUND_MESSAGE)


# ---------------------------------------------------------------------------
# 行尾处理与 diff
# ---------------------------------------------------------------------------


def detect_line_ending(text: str) -> str:
    """返回 "\\r\\n" 或 "\\n": 按出现次数取多数, 平局或无换行偏向 "\\n"."""
    crlf_count = text.count("\r\n")
    lf_count = text.count("\n") - crlf_count
    return "\r\n" if crlf_count > lf_count else "\n"


def normalize_line_endings(text: str) -> str:
    """把 CRLF 归一为 LF (孤立的 \\r 原样保留)."""
    return text.replace("\r\n", "\n")


def convert_to_line_ending(text: str, ending: str) -> str:
    """先归一再转换到指定行尾风格 (ending 取 "\\n" 或 "\\r\\n")."""
    normalized = normalize_line_endings(text)
    if ending == "\r\n":
        return normalized.replace("\n", "\r\n")
    return normalized


def make_unified_diff(old_text: str, new_text: str, display_path: str) -> str:
    """生成 unified diff 文本, 超过 DIFF_MAX_CHARS 时截断并附提示."""
    diff_lines = difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        fromfile=f"a/{display_path}",
        tofile=f"b/{display_path}",
        lineterm="",
    )
    diff = "\n".join(diff_lines)
    if len(diff) > DIFF_MAX_CHARS:
        notice = "\n...[diff truncated]"
        diff = diff[: DIFF_MAX_CHARS - len(notice)] + notice
    return diff
