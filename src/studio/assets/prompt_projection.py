from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Mapping

from .bindings import (
    ATOMIC_REFERENCE_TOKEN_RE,
    binding_token_matches_source_kind,
    binding_token_spans,
)
from ..core.prompt_wrap import break_between, is_blank
from ..core.prompt_text import (
    prompt_token_needs_leading_separator,
    prompt_token_needs_separator,
    token_removal_edit,
)


@dataclass(frozen=True)
class PromptInlineToken:
    kind: str
    raw_start: int
    raw_end: int
    display_start: int
    display_end: int
    label_start: int
    label_end: int
    label: str
    raw_text: str
    canonical_text: str = ""
    binding_id: str = ""
    source_kind: str = ""

    def contains_display_position(self, index: int) -> bool:
        return self.display_start < index < self.display_end

@dataclass(frozen=True)
class PromptProjection:
    raw_text: str
    display_text: str
    tokens: tuple[PromptInlineToken, ...]
    # 输入法组字串 (拼音) 的显示片段: 只存在于显示文本, raw 宽度为 0。
    # 不放进 tokens, 避免被当成引用标签绘制/命中。
    preedit: PromptInlineToken | None = None
    line_breaks: tuple[PromptInlineToken, ...] = ()

    def display_lines(self) -> tuple[tuple[int, int], ...]:
        """Rows owned by this projection, excluding their newline characters."""
        lines, start = [], 0
        for line in self.display_text.split("\n"):
            end = start + len(line)
            lines.append((start, end))
            start = end + 1
        return tuple(lines)

    def skip_visual_break(self, index: int, previous_raw: int | None, direction: int) -> int:
        """Do not create a second horizontal caret stop for an automatic break."""
        for token in self.line_breaks:
            if token.display_start <= index <= token.display_end:
                edge = token.display_start if direction < 0 else token.display_end
                return max(0, min(len(self.display_text), edge + direction * int(previous_raw == token.raw_start)))
        return index

    def _mapping_tokens(self) -> tuple[PromptInlineToken, ...]:
        if self.preedit is None and not self.line_breaks:
            return self.tokens
        preedit = (self.preedit,) if self.preedit is not None else ()
        breaks = tuple(token for token in self.line_breaks if self.preedit is None
                       or not self.preedit.display_start <= token.display_start < self.preedit.display_end)
        return tuple(sorted((*self.tokens, *breaks, *preedit),
                            key=lambda token: (token.display_start, token.kind != "preedit")))

    def display_to_raw(self, index: int, bias: str = "nearest") -> int:
        index = max(0, min(index, len(self.display_text)))
        raw_delta = 0
        for token in self._mapping_tokens():
            if index < token.display_start:
                return index + raw_delta
            if index == token.display_start:
                return token.raw_start
            if index == token.display_end:
                return token.raw_end
            if token.contains_display_position(index):
                if bias == "left":
                    return token.raw_start
                if bias == "right":
                    return token.raw_end
                left = index - token.display_start
                right = token.display_end - index
                return token.raw_start if left <= right else token.raw_end
            raw_delta = token.raw_end - token.display_end
        return index + raw_delta

    def raw_to_display(self, index: int, bias: str = "nearest") -> int:
        index = max(0, min(index, len(self.raw_text)))
        display_delta = 0
        for token in self._mapping_tokens():
            if index < token.raw_start:
                return index + display_delta
            if token.kind in {"preedit", "wrap"} and index == token.raw_start:
                # 光标停在组字串之后, 与常见编辑器一致
                return token.display_start if token.kind == "wrap" and bias == "left" else token.display_end
            if index == token.raw_start:
                return token.display_start
            if index == token.raw_end:
                return token.display_end
            if token.raw_start < index < token.raw_end:
                if bias == "left":
                    return token.display_start
                if bias == "right":
                    return token.display_end
                left = index - token.raw_start
                right = token.raw_end - index
                return token.display_start if left <= right else token.display_end
            display_delta = token.display_end - token.raw_end
        return index + display_delta

    def token_containing_display_position(self, index: int) -> PromptInlineToken | None:
        for token in self.tokens:
            if token.contains_display_position(index):
                return token
        return None

    def token_for_raw_span(self, start: int, end: int) -> PromptInlineToken | None:
        for token in self.tokens:
            if token.raw_start == start and token.raw_end == end:
                return token
        return None


def with_ime_preedit(projection: PromptProjection, raw_cursor: int | None, text: str) -> PromptProjection:
    """把输入法组字串插入显示文本的光标处, 由原生输入框就地排版 (占位、折行)。"""
    if not text:
        return projection
    raw_cursor = len(projection.raw_text) if raw_cursor is None else max(0, min(raw_cursor, len(projection.raw_text)))
    start = projection.raw_to_display(raw_cursor, "right")
    width = len(text)
    tokens = tuple(
        replace(token, display_start=token.display_start + width, display_end=token.display_end + width,
                label_start=token.label_start + width, label_end=token.label_end + width)
        if token.display_start >= start else token
        for token in projection.tokens
    )
    preedit = PromptInlineToken(
        kind="preedit", raw_start=raw_cursor, raw_end=raw_cursor,
        display_start=start, display_end=start + width,
        label_start=start, label_end=start + width, label=text, raw_text="",
    )
    display = projection.display_text[:start] + text + projection.display_text[start:]
    breaks = tuple(
        replace(token, display_start=token.display_start + width, display_end=token.display_end + width,
                label_start=token.label_start + width, label_end=token.label_end + width)
        if token.display_start >= start else token
        for token in projection.line_breaks
    )
    return PromptProjection(projection.raw_text, display, tokens, preedit, breaks)


def copy_raw_selection(projection: PromptProjection, selection: tuple[int, int] | None) -> bool:
    """输入框处理 Ctrl+C/X 后调用: 用选区对应的 raw 文本覆盖剪贴板。

    原生输入框只会复制显示文本 (引用标签), 粘贴回来就成了普通文字; raw 文本里的
    引用记号粘贴后会被重新识别为引用。``selection`` 为本帧编辑前的显示字符选区。
    """
    try:
        from slimgui import imgui
    except ImportError:
        return False
    io = imgui.get_io()
    if not selection or selection[0] == selection[1] or not (io.key_ctrl or io.key_super):
        return False
    if not (imgui.is_key_pressed(imgui.Key.KEY_C, repeat=False)
            or imgui.is_key_pressed(imgui.Key.KEY_X, repeat=False)):
        return False
    lo, hi = sorted(selection)
    raw_start = projection.display_to_raw(lo, "left")
    raw_end = projection.display_to_raw(hi, "right")
    value = projection.raw_text[raw_start:raw_end]
    if not value:
        return False
    try:
        import bpy

        bpy.context.window_manager.clipboard = value
    except Exception:
        return False
    return True


@dataclass(frozen=True)
class PromptEditResult:
    raw_text: str
    cursor_raw: int
    atomic: bool = False
    inserted_text: str = ""


def _fit_display_label(
    label: str,
    leading_gap: str,
    trailing_gap: str,
    wrap_width: float,
    measure_text: Callable[[str], float],
) -> str:
    if measure_text(leading_gap + label + trailing_gap) <= wrap_width:
        return label
    ellipsis = "..."
    lo, hi = 0, len(label)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = label[:mid] + ellipsis
        if measure_text(leading_gap + candidate + trailing_gap) <= wrap_width:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def layout_prompt_projection(
    projection: PromptProjection,
    wrap_width: float,
    measure_text: Callable[[str], float],
) -> PromptProjection:
    """Fit generation labels, then use the shared atomic row layout.

    Native InputText must render these explicit rows without WORD_WRAP.
    """
    if wrap_width <= 0.0:
        return projection

    chunks: list[str] = []
    tokens: list[PromptInlineToken] = []
    source_cursor = 0
    display_cursor = 0
    for token in projection.tokens:
        ordinary = projection.display_text[source_cursor : token.display_start]
        chunks.append(ordinary)
        display_cursor += len(ordinary)

        leading_gap = projection.display_text[token.display_start : token.label_start]
        trailing_gap = projection.display_text[token.label_end : token.display_end]
        label = _fit_display_label(
            projection.display_text[token.label_start : token.label_end],
            leading_gap,
            trailing_gap,
            wrap_width,
            measure_text,
        )
        piece = leading_gap + label + trailing_gap
        display_start = display_cursor
        label_start = display_cursor + len(leading_gap)
        chunks.append(piece)
        display_cursor += len(piece)
        tokens.append(
            replace(
                token,
                display_start=display_start,
                display_end=display_cursor,
                label_start=label_start,
                label_end=label_start + len(label),
            )
        )
        source_cursor = token.display_end
    chunks.append(projection.display_text[source_cursor:])
    fitted = PromptProjection(projection.raw_text, "".join(chunks), tuple(tokens))
    return wrap_atomic_projection(fitted, wrap_width, measure_text)


def wrap_atomic_projection(
    projection: PromptProjection,
    wrap_width: float,
    measure_text: Callable[[str], float],
) -> PromptProjection:
    """Own all visual rows; native InputText must render without WORD_WRAP.

    Rows break between words like the native word wrap: after blanks (which may
    hang past the row end), after sentence punctuation and at Han/kana edges
    (``core.prompt_wrap.break_between``). A badge belongs to the word around it
    and stays indivisible; only a word wider than a whole row fills it unit by
    unit.
    Whitespace remains authored text, and only explicit newlines force a break.
    Every soft break maps to an empty raw span. No native word-wrap pass follows.
    """
    if wrap_width <= 0:
        return projection
    if projection.line_breaks:
        positions = [token.display_start for token in projection.line_breaks]
        def unshift(token: PromptInlineToken) -> PromptInlineToken:
            return replace(token,
                           display_start=token.display_start - bisect_left(positions, token.display_start),
                           display_end=token.display_end - bisect_left(positions, token.display_end),
                           label_start=token.label_start - bisect_left(positions, token.label_start),
                           label_end=token.label_end - bisect_left(positions, token.label_end))
        excluded = set(positions)
        projection = PromptProjection(
            projection.raw_text,
            "".join(char for index, char in enumerate(projection.display_text) if index not in excluded),
            tuple(unshift(token) for token in projection.tokens),
            unshift(projection.preedit) if projection.preedit is not None else None,
        )
    text = projection.display_text

    def units() -> Iterable[tuple[int, int]]:
        cursor = 0
        for token in projection.tokens:
            for index in range(cursor, token.display_start):
                yield index, index + 1
            yield token.display_start, token.display_end
            cursor = token.display_end
        for index in range(cursor, len(text)):
            yield index, index + 1

    badges = {token.display_start for token in projection.tokens}
    positions: list[int] = []
    line_start = 0
    word_start = None  # the last break opportunity on this row
    previous, previous_badge = "", False
    for start, end in units():
        unit, badge = text[start:end], start in badges
        if unit == "\n":
            line_start, word_start, previous, previous_badge = end, None, "", False
            continue
        # A badge belongs to the word around it; only blanks separate it.
        previous_blank = not previous_badge and is_blank(previous)
        unit_blank = not badge and is_blank(unit)
        if start > line_start and ((previous_blank and not unit_blank) or (
                not badge and not previous_badge and break_between(previous, unit))):
            word_start = start
        # Blanks never wrap a row; they hang at its end like the native word wrap.
        if not unit_blank and start > line_start and measure_text(text[line_start:end]) > wrap_width:
            # The word moves down when it fits a row; a longer word fills this row.
            fits = word_start is not None and word_start > line_start and measure_text(text[word_start:end]) <= wrap_width
            line_start = word_start if fits else start
            positions.append(line_start)
            word_start = None
        previous, previous_badge = unit, badge
    if not positions:
        return projection

    def shift(token: PromptInlineToken) -> PromptInlineToken:
        return replace(token,
                       display_start=token.display_start + bisect_left(positions, token.display_start + 1),
                       display_end=token.display_end + bisect_left(positions, token.display_end),
                       label_start=token.label_start + bisect_left(positions, token.label_start + 1),
                       label_end=token.label_end + bisect_left(positions, token.label_end))

    chunks: list[str] = []
    breaks: list[PromptInlineToken] = []
    start = 0
    for offset, position in enumerate(positions):
        chunks.extend((text[start:position], "\n"))
        display = position + offset
        raw = projection.display_to_raw(position)
        breaks.append(PromptInlineToken("wrap", raw, raw, display, display + 1, display, display + 1, "", ""))
        start = position
    chunks.append(text[start:])
    return PromptProjection(projection.raw_text, "".join(chunks), tuple(shift(token) for token in projection.tokens),
                            shift(projection.preedit) if projection.preedit is not None else None, tuple(breaks))


@dataclass
class _TokenCandidate:
    kind: str
    raw_start: int
    raw_end: int
    label: str
    raw_text: str
    canonical_text: str = ""
    binding_id: str = ""
    source_kind: str = ""


def _binding_attr(binding, name: str, default=""):
    return getattr(binding, name, default)


def build_prompt_projection(
    raw_text: str,
    bindings: Iterable[object],
    reference_labels: Mapping[str, str] | None = None,
    valid_reference_tokens: set[str] | None = None,
) -> PromptProjection:
    candidates: list[_TokenCandidate] = []
    reference_labels = reference_labels or {}

    for match in ATOMIC_REFERENCE_TOKEN_RE.finditer(raw_text):
        token_text = match.group(0)
        if (
            valid_reference_tokens is not None
            and token_text not in valid_reference_tokens
        ):
            continue
        label = str(reference_labels.get(token_text) or match.group(1))
        candidates.append(
            _TokenCandidate(
                kind="reference",
                raw_start=match.start(),
                raw_end=match.end(),
                label=label,
                raw_text=token_text,
                canonical_text=f"[{match.group(1)}]",
            )
        )

    for binding in bindings:
        display_name = str(_binding_attr(binding, "display_name") or "")
        token_text = str(_binding_attr(binding, "token_text") or "")
        source_kind = str(_binding_attr(binding, "source_kind") or "")
        if source_kind != "asset" or not binding_token_matches_source_kind(source_kind, token_text):
            continue
        binding_id = str(_binding_attr(binding, "id") or "")
        canonical_text = str(_binding_attr(binding, "canonical_text") or "")
        for start, end in binding_token_spans(raw_text, token_text):
            existing = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate.raw_start == start and candidate.raw_end == end
                ),
                None,
            )
            if existing is not None:
                existing.binding_id = binding_id
                existing.source_kind = source_kind
                if display_name:
                    existing.label = display_name
                if canonical_text:
                    existing.canonical_text = canonical_text
                continue
            candidates.append(
                _TokenCandidate(
                    kind="binding",
                    raw_start=start,
                    raw_end=end,
                    label=display_name or token_text,
                    raw_text=token_text,
                    canonical_text=canonical_text,
                    binding_id=binding_id,
                    source_kind=source_kind,
                )
            )

    candidates.sort(key=lambda candidate: (candidate.raw_start, -(candidate.raw_end - candidate.raw_start)))
    accepted: list[_TokenCandidate] = []
    raw_cursor = 0
    for candidate in candidates:
        if candidate.raw_start < raw_cursor or candidate.raw_end <= candidate.raw_start:
            continue
        accepted.append(candidate)
        raw_cursor = candidate.raw_end

    chunks: list[str] = []
    tokens: list[PromptInlineToken] = []
    raw_cursor = 0
    display_cursor = 0
    previous_candidate: _TokenCandidate | None = None
    previous_had_virtual_gap = False
    for candidate in accepted:
        prefix = raw_text[raw_cursor : candidate.raw_start]
        chunks.append(prefix)
        display_cursor += len(prefix)
        display_start = display_cursor
        virtual_leading = prompt_token_needs_leading_separator(
            raw_text[: candidate.raw_start]
        ) and not (
            previous_candidate is not None
            and previous_candidate.raw_end == candidate.raw_start
            and previous_had_virtual_gap
        )
        virtual_gap = candidate.raw_end == len(raw_text) or prompt_token_needs_separator(
            raw_text[candidate.raw_end :]
        )
        display_piece = (
            (" " if virtual_leading else "")
            + candidate.label
            + (" " if virtual_gap else "")
        )
        label_start = display_start + int(virtual_leading)
        label_end = label_start + len(candidate.label)
        chunks.append(display_piece)
        display_cursor += len(display_piece)
        tokens.append(
            PromptInlineToken(
                kind=candidate.kind,
                raw_start=candidate.raw_start,
                raw_end=candidate.raw_end,
                display_start=display_start,
                display_end=display_cursor,
                label_start=label_start,
                label_end=label_end,
                label=candidate.label,
                raw_text=candidate.raw_text,
                canonical_text=candidate.canonical_text,
                binding_id=candidate.binding_id,
                source_kind=candidate.source_kind,
            )
        )
        raw_cursor = candidate.raw_end
        previous_candidate = candidate
        previous_had_virtual_gap = virtual_gap
    chunks.append(raw_text[raw_cursor:])
    return PromptProjection(raw_text, "".join(chunks), tuple(tokens))


def reconcile_display_edit(
    projection: PromptProjection,
    edited_display: str,
    old_edit_range: tuple[int, int] | None = None,
    *,
    delete_direction: int = 0,
) -> PromptEditResult:
    before = projection.display_text
    if edited_display == before:
        return PromptEditResult(projection.raw_text, len(projection.raw_text))

    edit_parts: tuple[int, int, str] | None = None
    if old_edit_range is not None:
        old_start, old_end = sorted(old_edit_range)
        old_start = max(0, min(old_start, len(before)))
        old_end = max(old_start, min(old_end, len(before)))
        inserted_len = len(edited_display) - (len(before) - (old_end - old_start))
        if inserted_len >= 0:
            new_end = old_start + inserted_len
            if (
                edited_display[:old_start] == before[:old_start]
                and edited_display[new_end:] == before[old_end:]
            ):
                edit_parts = (old_start, old_end, edited_display[old_start:new_end])

    if edit_parts is None:
        prefix = 0
        prefix_limit = min(len(before), len(edited_display))
        while prefix < prefix_limit and before[prefix] == edited_display[prefix]:
            prefix += 1

        suffix = 0
        suffix_limit = min(len(before) - prefix, len(edited_display) - prefix)
        while suffix < suffix_limit and before[-(suffix + 1)] == edited_display[-(suffix + 1)]:
            suffix += 1

        old_start = prefix
        old_end = len(before) - suffix
        new_end = len(edited_display) - suffix
        inserted = edited_display[prefix:new_end]
    else:
        old_start, old_end, inserted = edit_parts

    if old_start == old_end:
        raw_start = projection.display_to_raw(old_start, "nearest")
        raw_end = raw_start
        touched_token = False
    else:
        raw_start = projection.display_to_raw(old_start, "left")
        raw_end = projection.display_to_raw(old_end, "right")
        deleting_wrap = any(token.display_start == old_start and token.display_end == old_end
                            for token in projection.line_breaks)
        if raw_start == raw_end and not inserted and delete_direction and deleting_wrap:
            # A visual wrap is not an authored newline. Backspace/Delete
            # crosses it and edits the adjacent raw character in one press.
            raw_start = max(0, raw_start - int(delete_direction < 0))
            raw_end = min(len(projection.raw_text), raw_end + int(delete_direction > 0))
        touched_token = False
        for token in projection.tokens:
            if raw_start < token.raw_end and raw_end > token.raw_start:
                touched_token = True
                raw_start = min(raw_start, token.raw_start)
                raw_end = max(raw_end, token.raw_end)

    replacement = inserted
    cursor_raw = raw_start + len(replacement)
    if touched_token:
        if not inserted:
            raw_start, raw_end, replacement = token_removal_edit(
                projection.raw_text,
                raw_start,
                raw_end,
            )
            cursor_raw = raw_start
        else:
            prefix = projection.raw_text[:raw_start]
            suffix = projection.raw_text[raw_end:]
            if (
                prompt_token_needs_leading_separator(prefix)
                and prompt_token_needs_separator(replacement)
            ):
                replacement = " " + replacement
            cursor_raw = raw_start + len(replacement)
            if (
                prompt_token_needs_leading_separator(replacement)
                and prompt_token_needs_separator(suffix)
            ):
                replacement += " "

    raw_text = projection.raw_text[:raw_start] + replacement + projection.raw_text[raw_end:]
    return PromptEditResult(
        raw_text,
        cursor_raw,
        atomic=touched_token,
        inserted_text=inserted,
    )


def move_prompt_token(
    raw_text: str,
    token_start: int,
    token_end: int,
    insert_at: int,
    *,
    copy: bool = False,
) -> str:
    """Move or copy only the token span, preserving all surrounding text verbatim."""
    if token_end <= token_start or token_start < 0 or token_end > len(raw_text):
        return raw_text
    insert_at = max(0, min(insert_at, len(raw_text)))
    if token_start < insert_at < token_end:
        return raw_text
    token = raw_text[token_start:token_end]
    if copy:
        return raw_text[:insert_at] + token + raw_text[insert_at:]
    remaining = raw_text[:token_start] + raw_text[token_end:]
    if insert_at >= token_end:
        insert_at -= len(token)
    return remaining[:insert_at] + token + remaining[insert_at:]
