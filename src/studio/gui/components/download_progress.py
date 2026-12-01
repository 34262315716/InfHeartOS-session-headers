"""Draw-only progress card for on-demand component downloads and long local work.

The owner keeps all business state and its own action buttons; this renderer
paints a title, the shared update progress bar and one detail line in the
current font, so the feature and the gallery specimen look identical.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from slimgui import imgui

from ..app.themes.update_presentation import UpdatePresentationColors
from ..paint import draw_ellipsized_text
from .update_presentation import draw_progress_bar

Point = tuple[float, float]

_MB = 1024.0 * 1024.0


class DownloadTone(Enum):
    NORMAL = "normal"
    DANGER = "danger"


@dataclass(frozen=True)
class DownloadProgressSpec:
    title: str
    detail: str = ""
    # ``None`` paints the indeterminate segment (installing, waiting for size).
    fraction: float | None = None
    tone: DownloadTone = DownloadTone.NORMAL


def format_transfer(done: int, total: int, speed: float) -> str:
    """``12.5 / 220.0 MB · 8.4 MB/s``; the speed is omitted until it is measured."""
    text = f"{done / _MB:.1f} / {total / _MB:.1f} MB"
    if speed > 0.0:
        text += f" · {speed / _MB:.1f} MB/s"
    return text


def format_size(size: int) -> str:
    return f"{size / _MB:.0f} MB" if size >= 10 * _MB else f"{size / _MB:.1f} MB"


def download_progress_height(unit: float) -> float:
    line = imgui.get_text_line_height()
    return line + 6 * unit + 8 * unit + 6 * unit + line


def draw_download_progress(dl: imgui.DrawList, pmin: Point, width: float, spec: DownloadProgressSpec,
                           colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
    """``t``: seconds since the state appeared, or ``None`` for the settled frame."""
    x, y = pmin
    line = imgui.get_text_line_height()
    draw_ellipsized_text(dl, (x, y), (x + width, y + line), spec.title, colors.text)
    y += line + 6 * unit
    if spec.tone is DownloadTone.DANGER:
        # A failed run keeps its reached fraction but drops the travelling sheen.
        draw_progress_bar(dl, (x, y), (x + width, y + 8 * unit), spec.fraction or 0.0, colors, unit, None)
    else:
        draw_progress_bar(dl, (x, y), (x + width, y + 8 * unit), spec.fraction, colors, unit, t)
    y += 8 * unit + 6 * unit
    if spec.detail:
        tint = colors.danger if spec.tone is DownloadTone.DANGER else colors.muted
        draw_ellipsized_text(dl, (x, y), (x + width, y + line), spec.detail, tint)
