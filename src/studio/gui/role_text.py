"""Draw-list text in a ``gui/typography`` role: the face it names, at its size for the caller's design unit.

Surfaces that lay out text with a draw list (the wallet, server cards, the
usage plan, the companion's dialogue) measure and draw through these helpers,
so a size always comes from a type role and the Interface text size
preference still applies on top.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from .paint import draw_ellipsized_text
from .typography import TextRole, font_px

if TYPE_CHECKING:
    from .app.renderer import FontManager

Point = tuple[float, float]


@dataclass(frozen=True)
class RoleFonts:
    """The packaged faces: ``heavy`` for heavy roles, ``regular`` for the rest (None keeps the current font)."""

    regular: imgui.Font | None = None
    heavy: imgui.Font | None = None

    def pick(self, role: TextRole) -> imgui.Font | None:
        return self.heavy if role.heavy else self.regular


def role_fonts(font_manager: FontManager | None) -> RoleFonts:
    if font_manager is None:
        return RoleFonts()
    return RoleFonts(font_manager.medium_font, font_manager.bold_font)


def push_role(fonts: RoleFonts, role: TextRole, unit: float) -> None:
    """Push ``role``'s face and size; pair with ``imgui.pop_font()``."""
    imgui.push_font(fonts.pick(role), font_px(role, unit))


def role_text_size(text: str, fonts: RoleFonts, role: TextRole, unit: float) -> tuple[float, float]:
    push_role(fonts, role, unit)
    try:
        width, height = imgui.calc_text_size(text)
        return float(width), float(height)
    finally:
        imgui.pop_font()


def role_text_width(text: str, fonts: RoleFonts, role: TextRole, unit: float) -> float:
    return role_text_size(text, fonts, role, unit)[0] if text else 0.0


def draw_role_text(dl: imgui.DrawList, lo: Point, hi: Point, text: str, color, fonts: RoleFonts, role: TextRole,
                   unit: float, align: Point = (0.0, 0.5)) -> bool:
    """One line in ``lo``-``hi``, ellipsized to fit; returns whether it was shortened."""
    if not text:
        return False
    push_role(fonts, role, unit)
    try:
        return draw_ellipsized_text(dl, lo, hi, text, color, align=align)
    finally:
        imgui.pop_font()


__all__ = ["RoleFonts", "draw_role_text", "push_role", "role_fonts", "role_text_size", "role_text_width"]
