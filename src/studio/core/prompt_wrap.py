"""Exact visual-line model for the bundled slimgui InputText WORD_WRAP mode.

The prompt overlay must place token highlights on the same visual lines that
``input_text_multiline`` renders. The bundled slimgui wheel vendors Dear ImGui
1.92.4, whose word-wrap InputText builds its line index from
``ImFontCalcWordWrapPositionEx(..., ImDrawTextFlags_WrapKeepBlanks)`` inside
``InputTextLineIndexBuild``. This module is a faithful Python port of those two
functions, including SlimGUI 0.7.9's Han/kana boundary patch. Measurements are
provided by a ``measure(text) -> width`` callable; no ImGui context is needed.
The installed wheel's version selects the default rules once, so platforms
still bundling 0.7.7/0.7.8 keep matching their native editor. Tests can select
either model explicitly with ``cjk_wrap``.

Port notes (verified against the vendored binary, see
``tests/generation/test_prompt_token_projection.py``):

- Words are runs of non-blank characters; ``' '``, ``'\\t'`` and U+3000 are
  blanks. A break opportunity exists after every punctuation character in
  ``.,;!?"`` plus U+3001/U+3002 (also before digits; the digit exception only
  exists in newer upstream ImGui, not in 1.92.4).
- SlimGUI 0.7.9 adds boundaries between Han/kana and adjacent words, with
  common opening/closing punctuation, combining-mark and nonbreaking rules.
  General quotes alone never split a Latin contraction or emoji sequence.
- ``WrapKeepBlanks``: blanks between words stay at the end of the previous
  visual line when the line including the next word's first character still
  fits; the next line then starts at that word.
- The overflow test ignores the width of a trailing blank run, so trailing
  blanks may hang past the wrap width without wrapping.
- A word that cannot fit on a whole line by itself is cut at character
  granularity; a too-small wrap width still consumes one character per line.
- ``'\\r'`` is skipped without width and without ending a word run; ``'\\n'``
  terminates the scan directly.
- ``imgui.calc_text_size`` returns ``trunc(float32(raw + 0.99999))`` of the raw
  advance sum, so raw-width comparisons escalate to a concatenated
  re-measurement when the one-pixel ceiling band is ambiguous.

Unlike the truncated inactive-input index inside 1.92.4, this model always
appends the empty visual row that a trailing newline creates, because caret
placement and drag/drop need a rectangle for that row.
"""

from __future__ import annotations

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import Callable, List, Tuple

MeasureFn = Callable[[str], float]

_PUNCT = frozenset('.,;!?"\u3001\u3002')
_PRECISION_REPEATS = 16
_CJK_OPENING = frozenset("([{‘“〈《「『【〔〖〘〚（［｛｢")
_CJK_CLOSING = frozenset(
    ")]},.:;!?’”…、。々〉》」』】〕〗〙〛〻"
    "ぁぃぅぇぉっゃゅょゎゕゖ\u3099\u309aゝゞ"
    "ァィゥェォッャュョヮヵヶ・ーヽヾ"
    "！％），．：；？］｝｡｣､･ﾞﾟ"
)
_CJK_GLUE = frozenset("\u00a0\u202f\u200d\u2060\ufeff")


@lru_cache(maxsize=1)
def _native_cjk_wrap_enabled() -> bool:
    """Resolve package metadata once; Dear ImGui's version stays at 1.92.4."""
    try:
        package_version = version("slimgui")
    except PackageNotFoundError:
        return True  # Pure/source-only use defaults to the current model.
    return tuple(int(part) for part in package_version.split(".")[:3]) >= (0, 7, 9)


def _is_cjk_character(code: int) -> bool:
    return (0x2E80 <= code <= 0x2FFF or 0x3040 <= code <= 0x30FF
            or 0x31F0 <= code <= 0x31FF or 0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF
            or 0xFF66 <= code <= 0xFF9D or 0x20000 <= code <= 0x2FA1F
            or 0x30000 <= code <= 0x323AF)


def _is_cjk_closing(char: str, code: int) -> bool:
    return (char in _CJK_CLOSING or 0x0300 <= code <= 0x036F
            or 0x31F0 <= code <= 0x31FF or 0xFF67 <= code <= 0xFF70
            or 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF)


def _is_cjk_punctuation(char: str, code: int) -> bool:
    return ((0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFF65)
            and (char in _CJK_OPENING or _is_cjk_closing(char, code)))


def _is_blank(ch: str) -> bool:
    return ch == " " or ch == "\t" or ch == "\u3000"


def is_blank(char: str) -> bool:
    """Blanks end a word; a soft-wrapped row may hang them past its width."""
    return _is_blank(char)


def break_between(previous: str, current: str, *, cjk_wrap: bool | None = None) -> bool:
    """A row may break between these two adjacent non-blank characters.

    The native word wrap's opportunities: after sentence punctuation, and (with
    the SlimGUI 0.7.9 rules) at Han/kana edges, but never before closing or
    after opening punctuation, nor around glue characters.
    """
    if not previous or not current or _is_blank(previous) or _is_blank(current):
        return False
    if previous in _PUNCT and current not in _PUNCT:
        return True
    if cjk_wrap is None:
        cjk_wrap = _native_cjk_wrap_enabled()
    if not cjk_wrap:
        return False
    previous_code, code = ord(previous), ord(current)
    edge = (previous_code >= 0x2000 or code >= 0x2000) and (
        _is_cjk_character(previous_code) or _is_cjk_character(code)
        or _is_cjk_punctuation(previous, previous_code) or _is_cjk_punctuation(current, code))
    return (edge and previous not in _CJK_OPENING and not _is_cjk_closing(current, code)
            and previous not in _CJK_GLUE and current not in _CJK_GLUE)


def _clean(segment: str) -> str:
    """Drop zero-width carriage returns exactly like the C scanner."""
    return segment.replace("\r", "") if "\r" in segment else segment


def _width_gt(segment: str, threshold: float, measure: MeasureFn) -> bool:
    """Mirror ImGui's raw ``width(segment) > threshold`` float comparison."""
    if not segment:
        return 0.0 > threshold
    ceil_width = measure(segment)
    if ceil_width <= threshold:
        return False
    if ceil_width - 1.0 > threshold:
        return True
    repeated = measure(segment * _PRECISION_REPEATS)
    return repeated - 0.5 > threshold * _PRECISION_REPEATS


def _width_lt(segment: str, threshold: float, measure: MeasureFn) -> bool:
    """Mirror ImGui's raw ``width(segment) < threshold`` float comparison."""
    if not segment:
        return 0.0 < threshold
    ceil_width = measure(segment)
    if ceil_width < threshold:
        return True
    if ceil_width - 1.0 >= threshold:
        return False
    repeated = measure(segment * _PRECISION_REPEATS)
    return repeated - 0.5 < threshold * _PRECISION_REPEATS


def calc_word_wrap_position(
    text: str,
    start: int,
    end: int,
    wrap_width: float,
    measure: MeasureFn,
    *,
    cjk_wrap: bool | None = None,
) -> int:
    """Return the next wrap index in ``[start, end]``.

    Equivalent to 1.92.4 ``ImFontCalcWordWrapPositionEx`` with
    ``ImDrawTextFlags_WrapKeepBlanks``: the result is either the index of a
    ``'\\n'``, a soft-break index, or ``end`` when everything fits.
    """
    if start >= end:
        return end
    if cjk_wrap is None:
        cjk_wrap = _native_cjk_wrap_enabled()

    newline = text.find("\n", start, end)
    scan_end = newline if newline != -1 else end
    if scan_end <= start:
        return newline if newline != -1 else end

    # The C overflow test 'line_width + word_width > wrap_width' excludes the
    # trailing blank run, so only non-blank characters can trigger overflow.
    lo, hi = start + 1, scan_end
    first_over = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if _width_gt(_clean(text[start:mid]), wrap_width, measure):
            first_over = mid - 1
            hi = mid - 1
        else:
            lo = mid + 1
    overflow = None
    if first_over is not None:
        pos = first_over
        while pos < scan_end and (_is_blank(text[pos]) or text[pos] == "\r"):
            pos += 1
        if pos < scan_end:
            overflow = pos
    if overflow is None:
        return newline if newline != -1 else end

    # Replay the word/blank state machine over [start, overflow] to recover the
    # C variables word_end / prev_word_end / word_width. Transcription details:
    # - word_end only advances inside a word run (or caps the run at a blank);
    #   the character that starts a new word does not advance it.
    # - A new word's first character is folded into line_width, so the current
    #   word_width accumulates from new_word_pos + 1.
    # - The KeepBlanks fit test uses line_width after absorbing that character.
    inside_word = True
    word_end = start
    word_width_from = start
    last_new_word: int | None = None
    word_end_at_new_word: int | None = None
    previous = ""
    previous_code = 0
    pos = start
    while pos <= overflow:
        ch = text[pos]
        if ch == "\r":
            pos += 1
            continue
        code = ord(ch)
        cjk_edge = cjk_wrap and (previous_code >= 0x2000 or code >= 0x2000) and (
            _is_cjk_character(previous_code) or _is_cjk_character(code)
            or _is_cjk_punctuation(previous, previous_code) or _is_cjk_punctuation(ch, code)
        )
        if pos != start and cjk_edge and not _is_blank(previous) and not _is_blank(ch):
            if (previous not in _CJK_OPENING and not _is_cjk_closing(ch, code)
                    and previous not in _CJK_GLUE and ch not in _CJK_GLUE):
                # Unlike the legacy blank/punctuation path, the native CJK
                # edge commits the prefix BEFORE absorbing this character.
                word_end = word_end_at_new_word = last_new_word = pos
                word_width_from = pos
            inside_word = True
        if _is_blank(ch):
            if inside_word:
                word_end = pos
            inside_word = False
        else:
            if inside_word:
                word_end = pos + 1
            else:
                word_end_at_new_word = word_end
                last_new_word = pos
                word_width_from = pos + 1
            inside_word = ch not in _PUNCT
        previous, previous_code = ch, code
        pos += 1

    if last_new_word is not None:
        if not _width_gt(
            _clean(text[start : last_new_word + 1]), wrap_width, measure
        ):
            prev_word_end = last_new_word
        else:
            prev_word_end = word_end_at_new_word
    else:
        prev_word_end = None

    break_index = overflow
    if _width_lt(_clean(text[word_width_from : overflow + 1]), wrap_width, measure):
        break_index = prev_word_end if prev_word_end is not None else word_end

    if break_index <= start:
        # Wrap width too small to fit anything: force one character forward.
        return min(start + 1, end)
    return break_index


def wrapped_line_starts(
    text: str,
    wrap_width: float,
    measure: MeasureFn,
    *,
    cjk_wrap: bool | None = None,
) -> List[int]:
    """Port of ``InputTextLineIndexBuild`` (word-wrap path): line start offsets."""
    starts: List[int] = []
    n = len(text)
    s = 0
    while s < n:
        starts.append(s)
        e = calc_word_wrap_position(text, s, n, wrap_width, measure, cjk_wrap=cjk_wrap)
        s = e + 1 if e < n and text[e] == "\n" else e
    if not starts:
        starts.append(0)
    if n > 0 and text[n - 1] == "\n":
        starts.append(n)
    return starts


def visual_line_ranges(
    text: str,
    wrap_width: float,
    measure: MeasureFn,
    *,
    cjk_wrap: bool | None = None,
) -> List[Tuple[int, int]]:
    """Visual line ``(start, end)`` ranges; ends exclude the terminating newline.

    Ranges are adjacent at soft wraps, skip exactly one character at explicit
    newlines, and include one empty trailing row after a trailing newline.
    """
    starts = wrapped_line_starts(text, wrap_width, measure, cjk_wrap=cjk_wrap)
    ranges: List[Tuple[int, int]] = []
    for index, line_start in enumerate(starts):
        if index + 1 < len(starts):
            nxt = starts[index + 1]
            line_end = nxt - 1 if nxt > 0 and text[nxt - 1] == "\n" else nxt
        else:
            line_end = len(text)
        ranges.append((line_start, line_end))
    return ranges
