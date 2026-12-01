"""Shared text roles in design pixels: the one place body and decision text take a font size from.

A design pixel is what a reader sees on a standard-density display at Blender's
default resolution scale. The Interface text size preference multiplies every
font on top (ImGui ``font_scale_main``), so roles never include it.

ImGui sizes a font by its line height. A Han character of the bundled InfHeart
Sans SC is about 0.69 of it, so the 18 px body draws 12.4 px glyphs, close to
the 13 px body text of the approved HTML designs (for example
``docs/design/references/asset-lifecycle``) and slightly larger than Blender's
own interface text.

``BODY`` is the text of the workbench: the font every Studio window starts
with, the FontManager's default content font and the Agent conversation at
100%. Raw ImGui units are two per design pixel at the 0.5 design scale, so
``BODY_BASE`` keeps the body in step with the raw-unit layouts around it:
18 px from the 0.5 scale up, and smaller with them below it. Decision dialogs
use ``font_base`` instead, whose ``ui_unit`` keeps their text readable below
the design scale because their geometry follows the same unit.
"""
from __future__ import annotations

from dataclasses import dataclass

from .display_scale import ui_unit

# FontManager multiplies every pushed base by its ``font_scale``.
FONT_MANAGER_SCALE = 1.25
# The theme's design scale: one design pixel is 1 / DESIGN_SCALE raw ImGui units.
DESIGN_SCALE = 0.5


@dataclass(frozen=True)
class TextRole:
    """A named size; ``heavy`` selects the heading face instead of the body face."""

    px: float
    heavy: bool = False


BODY = TextRole(18.0)
DIALOG_TITLE = TextRole(22.0, heavy=True)
DIALOG_BODY = BODY

# Text a user reads to make a decision is never drawn smaller than this,
# before the Interface text size preference enlarges it.
MIN_DECISION_TEXT_PX = 16.0
# Buttons a user answers with on scene surfaces such as the guide card.
ACTION = TextRole(MIN_DECISION_TEXT_PX)
# Short labels that name something already in view: guide chips, kinds and counters.
CAPTION = TextRole(15.0)

# The FontManager base of workbench body text in raw ImGui units.
BODY_BASE = BODY.px / DESIGN_SCALE / FONT_MANAGER_SCALE

# Wallet, usage and server surfaces (account center, HUD battery, viewport companion).
# The Tripo balance leads; Genesis CP follows; their notes are the decision minimum, a step above CAPTION.
WALLET_AMOUNT = TextRole(56.0, heavy=True)
WALLET_FRACTION = TextRole(30.0)
CP_AMOUNT = TextRole(36.0, heavy=True)
CP_FRACTION = TextRole(22.0)
SECTION_TITLE = TextRole(20.0, heavy=True)
CARD_TITLE = TextRole(24.0, heavy=True)
FIGURE = TextRole(30.0, heavy=True)
PACK_TITLE = TextRole(22.0, heavy=True)
LABEL = BODY
NOTE = TextRole(MIN_DECISION_TEXT_PX)
STRONG_NOTE = TextRole(MIN_DECISION_TEXT_PX, heavy=True)
# The companion speaks in the live commentary's dialogue size; her name and answers are one step smaller.
DIALOGUE_LINE = TextRole(20.0, heavy=True)
DIALOGUE_LABEL = TextRole(18.0, heavy=True)



# Token disclosures have the approved compact metadata density, independent of
# Agent chat text. Roles account for the bundled face's ~0.69 Han glyph ratio.
TOKEN_LABEL = TextRole(14.5)
TOKEN_NOTE = TextRole(13.0)
TOKEN_ROW = TextRole(16.0)
TOKEN_TITLE = TextRole(18.0, heavy=True)
TOKEN_VALUE = TextRole(24.0, heavy=True)
TOKEN_CONTEXT = TextRole(28.0)
TOKEN_TOTAL = TextRole(39.0)


def font_base(role: TextRole, screen_scale: float) -> float:
    """The FontManager base that draws ``role`` at its design size on this display."""
    return role.px * ui_unit(screen_scale) / FONT_MANAGER_SCALE


def font_px(role: TextRole, unit: float) -> float:
    """The ImGui font size of ``role`` where one design pixel is ``unit`` raw units (draw-list text)."""
    return role.px * unit


def chat_text_base(percent: float) -> float:
    """The Agent conversation's FontManager base at its own text size preference."""
    return BODY_BASE * percent / 100.0


__all__ = [
    "ACTION",
    "BODY",
    "BODY_BASE",
    "CAPTION",
    "CARD_TITLE",
    "CP_AMOUNT",
    "CP_FRACTION",
    "DESIGN_SCALE",
    "DIALOG_BODY",
    "DIALOG_TITLE",
    "DIALOGUE_LABEL",
    "DIALOGUE_LINE",
    "FIGURE",
    "FONT_MANAGER_SCALE",
    "LABEL",
    "MIN_DECISION_TEXT_PX",
    "NOTE",
    "PACK_TITLE",
    "SECTION_TITLE",
    "STRONG_NOTE",
    "TextRole",
    "TOKEN_LABEL",
    "TOKEN_NOTE",
    "TOKEN_ROW",
    "TOKEN_TITLE",
    "TOKEN_VALUE",
    "TOKEN_CONTEXT",
    "TOKEN_TOTAL",
    "WALLET_AMOUNT",
    "WALLET_FRACTION",
    "chat_text_base",
    "font_base",
    "font_px",
]
