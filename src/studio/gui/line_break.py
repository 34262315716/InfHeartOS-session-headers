"""Measured line breaking for interface text in Chinese, Japanese, Korean and English.

One rule set serves every locale, because the scripts decide it, not the UI language:

- Latin words and Hangul words break only at spaces (Korean separates words with
  spaces, so a break inside a Hangul run splits a word).
- Han ideographs and kana break between any two characters, except that closing
  punctuation, the prolonged sound mark and small kana never start a line and
  opening brackets never end one (Japanese kinsoku shori; Chinese uses the same
  marks).
- A number stays with what follows it: "12 assets", "12 个", "12件", "12개".
  U+00A0 and U+2060 join their neighbours too.

A single unit wider than the line still splits by character so nothing overflows.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

Measure = Callable[[str], float]
T = TypeVar("T")

# Closing punctuation, iteration and prolonged-sound marks and small kana.
_NO_LINE_START = frozenset(
    "、。，．,.!?！？:;：；)]}）］｝〕〉》」』】〙〗〟’”｠»ーゝゞヽヾ々〻"
    "ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ"
    "・…‥%％‰℃ ⁠")
_NO_LINE_END = frozenset("([{（［｛〔〈《「『【〘〖〝‘“｟« ⁠")


def _breaks_around(char: str) -> bool:
    """Han, kana and full-width forms break between characters; Hangul does not."""
    code = ord(char)
    if 0x3130 <= code <= 0x318F:  # Hangul compatibility jamo
        return False
    return (0x2E80 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF
            or 0xFF00 <= code <= 0xFFEF or 0x20000 <= code <= 0x3FFFF)


def break_units(text: str) -> tuple[str, ...]:
    """Split ``text`` into units a line may end after; trailing spaces stay with their unit."""
    atoms: list[str] = []
    index, length = 0, len(text)
    while index < length:
        char = text[index]
        if char == " ":
            if atoms:
                atoms[-1] += char
            else:
                atoms.append(char)
            index += 1
        elif _breaks_around(char):
            atoms.append(char)
            index += 1
        else:
            end = index
            while end < length and text[end] != " " and not _breaks_around(text[end]):
                end += 1
            atoms.append(text[index:end])
            index = end
    units: list[str] = []
    join_next = False
    for atom in atoms:
        if units and (join_next or atom[0] in _NO_LINE_START):
            units[-1] += atom
        else:
            units.append(atom)
        tail = atom.rstrip(" ")
        join_next = bool(tail) and (tail[-1] in _NO_LINE_END or tail[-1].isdigit())
    return tuple(units)


def _split_overlong(line: str, width: float, measure: Measure) -> tuple[list[str], str]:
    """Cut a line holding one unit wider than ``width`` into full lines plus a remainder."""
    lines: list[str] = []
    while len(line.rstrip()) > 1 and measure(line.rstrip()) > width:
        cut = 1
        while cut < len(line) and measure(line[:cut + 1]) <= width:
            cut += 1
        lines.append(line[:cut].rstrip())
        line = line[cut:].lstrip(" ")
    return lines, line


def wrap_lines(text: str, width: float, measure: Measure) -> tuple[str, ...]:
    """Wrap ``text`` to ``width`` by rendered size; every character is kept."""
    lines: list[str] = []
    line = ""
    for unit in break_units(text):
        candidate = line + unit
        if line and measure(candidate.rstrip()) > width:
            lines.append(line.rstrip())
            line = unit
        else:
            line = candidate
        full, line = _split_overlong(line, width, measure)
        lines.extend(full)
    if line.strip():
        lines.append(line.rstrip())
    return tuple(lines)


def first_fitting(candidates: Sequence[T], fits: Callable[[T], bool]) -> T:
    """The first candidate that fits, else the last one (the most compact).

    Callers list presentations from the fullest to the most compact; narrow
    space collapses them in that order instead of wrapping or ellipsizing.
    """
    for candidate in candidates[:-1]:
        if fits(candidate):
            return candidate
    return candidates[-1]
