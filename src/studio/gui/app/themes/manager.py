from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from .base import Theme
from .styles import ALL_THEMES, DEFAULT_THEME


CORNER_SMOOTHING_SCOPE_CONTROLS = "CONTROLS"
CORNER_SMOOTHING_SCOPE_SURFACES = "SURFACES"
CORNER_SMOOTHING_SCOPES = (
    CORNER_SMOOTHING_SCOPE_CONTROLS,
    CORNER_SMOOTHING_SCOPE_SURFACES,
)
CORNER_STYLES = ("THEME", "SQUARE", "ROUND", "SOFT")

# Blender stores EnumProperty numbers, not the displayed ordering. The first
# nineteen slots remain reserved. Retired values are decoded privately by the
# independent theme migration and never appear in public theme menus.
_PERSISTED_THEME_NUMBERS = {
    "neon": 1, "chili_quiet": 16, "chili_mist": 17, "chili_deepsea": 18, "tripo": 19,
}


class ThemeManager:
    _instance: "ThemeManager | None" = None

    def __init__(self) -> None:
        self._themes: dict[str, Theme] = {}
        self._theme_numbers = dict(_PERSISTED_THEME_NUMBERS)
        self._current_theme_name = DEFAULT_THEME.name
        self._current_base_theme: Theme = DEFAULT_THEME
        self._corner_smoothing = 0.0
        self._corner_radius_scale = 1.0
        self._corner_smoothing_scope = CORNER_SMOOTHING_SCOPE_CONTROLS
        self._corner_style = "THEME"
        self._resolved_themes: dict[tuple[str, float, float, str, str], Theme] = {}
        # Every setter and register() invalidates this strong reference before
        # resolving a changed theme. Draw calls can reuse it directly, and UI
        # token caches still observe a new theme identity after each change.
        self._resolved_current: Theme | None = None
        # Draw-only overrides never replace the live selection or preference
        # geometry. Context-local nesting also keeps separate UI contexts apart.
        self._preview_theme: ContextVar[Theme | None] = ContextVar("theme_preview", default=None)
        for theme in ALL_THEMES:
            self.register(theme)

    @classmethod
    def get_instance(cls) -> "ThemeManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def register(self, theme: Theme) -> None:
        if theme.name not in self._theme_numbers:
            self._theme_numbers[theme.name] = max(self._theme_numbers.values(), default=-1) + 1
        self._themes[theme.name] = theme
        if theme.name == self._current_theme_name:
            self._current_base_theme = theme
        self._resolved_themes.clear()
        self._resolved_current = None

    def get_base_theme(self, name: str | None = None) -> Theme:
        """Return the unscaled source theme used by live editing tools."""
        theme_name = self._current_theme_name if name is None else name
        return self._themes.get(theme_name, DEFAULT_THEME)

    @staticmethod
    def _clamp_corner_smoothing(value: float | int | None) -> float:
        try:
            return max(0.0, min(100.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    def get_theme(self, name: str | None = None) -> Theme:
        if name is None:
            preview = self._preview_theme.get()
            if preview is not None:
                return preview
            cached = self._resolved_current
            if cached is not None:
                return cached
            base_theme = self._current_base_theme
        else:
            base_theme = self.get_base_theme(name)
        resolved = self._resolve_theme(
            base_theme, self._corner_smoothing, self._corner_radius_scale,
            self._corner_smoothing_scope, self._corner_style,
        )
        if name is None:
            self._resolved_current = resolved
        return resolved

    def resolve_theme(
        self,
        name: str | None = None,
        *,
        corner_smoothing: float | int | None = 0.0,
        corner_radius_scale: float | int | None = 1.0,
        corner_smoothing_scope: str | None = CORNER_SMOOTHING_SCOPE_CONTROLS,
        corner_style: str | None = "THEME",
    ) -> Theme:
        """Resolve draft presentation without changing the live manager state."""
        smoothing = self._clamp_corner_smoothing(corner_smoothing)
        try:
            radius_scale = max(0.5, min(2.0, float(corner_radius_scale)))
        except (TypeError, ValueError):
            radius_scale = 1.0
        scope = str(corner_smoothing_scope or "").upper()
        if scope not in CORNER_SMOOTHING_SCOPES:
            scope = CORNER_SMOOTHING_SCOPE_CONTROLS
        style = str(corner_style or "").upper()
        if style not in CORNER_STYLES:
            style = "THEME"
        return self._resolve_theme(self.get_base_theme(name), smoothing, radius_scale, scope, style)

    @contextmanager
    def preview(self, theme: Theme) -> Iterator[Theme]:
        """Expose a temporary theme only while this synchronous draw is active."""
        token = self._preview_theme.set(theme)
        try:
            yield theme
        finally:
            self._preview_theme.reset(token)

    def _resolve_theme(
        self, base_theme: Theme, smoothing: float, radius_scale: float,
        scope: str, corner_style: str,
    ) -> Theme:
        smoothing = round(smoothing, 4)
        radius_scale = round(radius_scale, 4)
        if corner_style == "SQUARE":
            radius_scale = 0.0
            smoothing = 0.0
        elif corner_style == "ROUND":
            smoothing = 0.0
        key = (base_theme.name, smoothing, radius_scale, scope, corner_style)
        resolved = self._resolved_themes.get(key)
        if resolved is None:
            resolved = replace(
                base_theme,
                radius=replace(
                    base_theme.radius,
                    window=base_theme.radius.window * radius_scale,
                    panel=base_theme.radius.panel * radius_scale,
                    card=base_theme.radius.card * radius_scale,
                    control=base_theme.radius.control * radius_scale,
                    control_inner=base_theme.radius.control_inner * radius_scale,
                    popup=base_theme.radius.popup * radius_scale,
                    grab=base_theme.radius.grab * radius_scale,
                    scrollbar=base_theme.radius.scrollbar * radius_scale,
                    tab=base_theme.radius.tab * radius_scale,
                    smoothing=smoothing,
                    smoothing_scope=scope,
                    corner_style=corner_style,
                ),
            )
            # Draft sliders can visit many combinations in one session. Keep
            # recent immutable results bounded; the live theme owns a separate
            # strong reference and remains stable even if its entry is evicted.
            if len(self._resolved_themes) >= 128:
                self._resolved_themes.pop(next(iter(self._resolved_themes)))
            self._resolved_themes[key] = resolved
        return resolved

    def set_theme(self, name: str | None) -> Theme:
        next_name = name if name in self._themes else DEFAULT_THEME.name
        if next_name == self._current_theme_name:
            return self.get_theme()
        self._current_theme_name = next_name
        self._current_base_theme = self._themes.get(next_name, DEFAULT_THEME)
        self._resolved_current = None
        return self.get_theme()

    def set_corner_smoothing(self, value: float | int | None) -> Theme:
        """Set the session-wide continuous-corner amount and return the theme."""
        smoothing = self._clamp_corner_smoothing(value)
        if smoothing == self._corner_smoothing:
            return self.get_theme()
        self._corner_smoothing = smoothing
        self._resolved_themes.clear()
        self._resolved_current = None
        return self.get_theme()

    @property
    def corner_smoothing(self) -> float:
        return self._corner_smoothing

    def set_corner_radius_scale(self, value: float | int | None) -> Theme:
        """Scale semantic radii without changing pills or circular geometry."""
        try:
            scale = max(0.5, min(2.0, float(value)))
        except (TypeError, ValueError):
            scale = 1.0
        if scale == self._corner_radius_scale:
            return self.get_theme()
        self._corner_radius_scale = scale
        self._resolved_themes.clear()
        self._resolved_current = None
        return self.get_theme()

    @property
    def corner_radius_scale(self) -> float:
        return self._corner_radius_scale

    def set_corner_style(self, value: str | None) -> Theme:
        """Apply rectangle geometry without overwriting saved smoothing/radii."""
        style = str(value or "").upper()
        if style not in CORNER_STYLES:
            style = "THEME"
        if style == self._corner_style:
            return self.get_theme()
        self._corner_style = style
        self._resolved_themes.clear()
        self._resolved_current = None
        return self.get_theme()

    @property
    def corner_style(self) -> str:
        return self._corner_style

    def set_corner_smoothing_scope(self, value: str | None) -> Theme:
        """Set which Studio-drawn layers opt into continuous corners."""
        scope = str(value or "").upper()
        if scope not in CORNER_SMOOTHING_SCOPES:
            scope = CORNER_SMOOTHING_SCOPE_CONTROLS
        if scope == self._corner_smoothing_scope:
            return self.get_theme()
        self._corner_smoothing_scope = scope
        self._resolved_themes.clear()
        self._resolved_current = None
        return self.get_theme()

    @property
    def corner_smoothing_scope(self) -> str:
        return self._corner_smoothing_scope

    @property
    def theme_items(self) -> list[tuple[str, str, str]]:
        themes = self._themes.values()
        return [(theme.name, theme.display_name, "") for theme in themes]

    @property
    def preference_items(self) -> list[tuple[str, str, str, int]]:
        """Stable RNA enum numbers, independently of recommendation ordering."""
        return [(theme.name, theme.display_name, "", self._theme_numbers[theme.name])
                for theme in self._themes.values()]


theme_manager = ThemeManager.get_instance()


def get_theme(name: str | None = None) -> Theme:
    return theme_manager.get_theme(name)


def set_theme(name: str | None) -> Theme:
    return theme_manager.set_theme(name)


def get_theme_items() -> list[tuple[str, str, str]]:
    return theme_manager.theme_items
