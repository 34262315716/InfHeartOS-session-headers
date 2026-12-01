from __future__ import annotations

from ..base import Theme
from .neon import NEON_THEME
from .chili import CHILI_QUIET_THEME, CHILI_MIST_THEME, CHILI_DEEPSEA_THEME
from .tripo import TRIPO_THEME

# The preference default is Tripo (profiles without a saved theme use it); this
# is only the fallback for unknown names, matching the retired-theme migration.
DEFAULT_THEME = NEON_THEME
ALL_THEMES: tuple[Theme, ...] = (
    TRIPO_THEME, NEON_THEME, CHILI_QUIET_THEME, CHILI_MIST_THEME, CHILI_DEEPSEA_THEME,
)

__all__ = [
    "ALL_THEMES", "DEFAULT_THEME", "NEON_THEME", "TRIPO_THEME",
    "CHILI_QUIET_THEME", "CHILI_MIST_THEME", "CHILI_DEEPSEA_THEME",
]
