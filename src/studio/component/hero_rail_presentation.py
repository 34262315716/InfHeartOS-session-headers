"""Measured, readable companion summaries independent of viewport placement."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class RailText:
    lines: tuple[str, ...]
    widths: tuple[float, ...]
    advances: tuple[tuple[float, ...], ...]
    size: float
    line_height: float
    truncated: bool

    @property
    def height(self) -> float:
        return len(self.lines) * self.line_height

    @property
    def width(self) -> float:
        return max(self.widths, default=0.0)


def measured_lines(text: str, width: float, size: float, measure: Callable[[str], float],
                   *, max_lines: int, leading: float = 1.5) -> RailText:
    """Wrap CJK and long words with the actual font; never shrink the glyphs."""
    remaining = str(text or "").strip()
    lines: list[str] = []
    width = max(1.0, width)
    while remaining and len(lines) < max_lines:
        paragraph, separator, rest = remaining.partition("\n")
        if not paragraph:
            lines.append("")
            remaining = rest
            continue
        lo, hi = 0, len(paragraph)
        while lo < hi:
            middle = (lo + hi + 1) // 2
            if measure(paragraph[:middle]) <= width:
                lo = middle
            else:
                hi = middle - 1
        end = max(1, lo)
        if end < len(paragraph):
            # Keep western words together where possible. CJK text can break
            # at any measured character boundary, including mixed sentences.
            space = paragraph.rfind(" ", 0, end + 1)
            if space > max(0, end // 2):
                end = space
            remaining = paragraph[end:].lstrip() + (separator + rest if separator else "")
        else:
            remaining = rest
        lines.append(paragraph[:end].rstrip())
    truncated = bool(remaining)
    if truncated and lines:
        last = lines[-1].rstrip()
        while last and measure(last + "…") > width:
            last = last[:-1].rstrip()
        lines[-1] = last + "…"
    advances = tuple(tuple([0.0] + [measure(line[:i]) for i in range(1, len(line) + 1)]) for line in lines)
    return RailText(tuple(lines), tuple(measure(line) for line in lines), advances,
                    size, size * leading, truncated)


def speech_excerpt(text: str) -> str:
    """Prefer a complete authored sentence before measuring a long utterance."""
    value = " ".join(str(text or "").split())
    if len(value) <= 95:
        return value
    end = next((match.end() for match in re.finditer(r"[。！？!?](?:[”’\"])?|\.(?:\s|$)", value)
                if match.end() >= 28), None)
    return value[:end] if end is not None and end <= 150 else value


def profile_sections(hero: dict, translate: Callable[[str], str]) -> tuple[tuple[str, str], ...]:
    """Only projected facts become results; personality stays in the dossier."""
    sections = []
    assignment = str(hero.get("assignment") or hero.get("assignment_label") or "").strip()
    label = str(hero.get("assignment_label") or "").strip()
    if assignment:
        heading = translate("Responsibility")
        if label and label != assignment:
            heading += " · " + translate(label)
        sections.append((heading, translate(assignment)))
    progress = str(hero.get("display_progress") or hero.get("progress") or "").strip()
    if progress and progress != str(hero.get("display_label") or "").strip():
        sections.append((translate("Progress"), translate(progress)))
    result = str(hero.get("result_summary") or "").strip()
    if result:
        sections.append((translate("This round's result"), translate(result)))
    if not sections:
        sections.append((translate("Responsibility"), translate("Ready to help with this task.")))
    return tuple(sections)
