"""Local, clipped examples of the presentation preferences being edited.

These scenes only paint: they create no controls, start no tasks, play no audio,
and never install a draft theme in the application's theme manager. The host
reserves one stable viewport; overflowing large text is clipped, never scaled
back down to make a selected UI size look smaller than it really is.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import cos, floor, pi, sin
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..agent.ui.chat_palette import chat_visuals
from ..customization.model import DIRECTION_PRESETS
from ..gui.app.themes.styles import ALL_THEMES, DEFAULT_THEME
from ..gui.paint import draw_smooth_rect_filled
from .customization_preview_model import (
    PreviewSnapshot, assistant_preview, audio_policy, density_preview, effects_preview,
    narration_preview, scale_preview, suggestion_preview,
)
from .customization_wizard_model import option_label
from .customization_wizard_style import solid_preview

if TYPE_CHECKING:
    from ..gui.app.themes.base import Color, Theme

Vec2 = tuple[float, float]
Rect = tuple[Vec2, Vec2]
THEME_SAMPLES = ("conversation", "image", "settings")
_THEMES = {theme.name: theme for theme in ALL_THEMES}


@dataclass(frozen=True)
class SceneResult:
    scene: str
    bounds: Rect
    content_bottom: float
    clipped: bool
    labels: tuple[str, ...]
    rectangles: tuple[tuple[str, Vec2, Vec2], ...]


@dataclass(frozen=True)
class _Palette:
    background: Color
    surface: Color
    raised: Color
    text: Color
    muted: Color
    border: Color
    accent: Color
    primary: Color
    primary_text: Color
    button: Color
    button_text: Color
    input: Color
    success: Color
    warning: Color
    user_bubble: Color
    user_text: Color


_PALETTE_CACHE: tuple[Theme, _Palette] | None = None


def _palette(theme: Theme) -> _Palette:
    global _PALETTE_CACHE
    cached = _PALETTE_CACHE
    if cached is not None and cached[0] is theme:
        return cached[1]
    p, buttons = theme.palette, theme.controls.buttons
    chat = chat_visuals(theme)
    background = solid_preview(p.bg_base)
    colors = _Palette(
        background, solid_preview(p.surface, background),
        solid_preview(p.surface_raised, background), p.text, p.text_muted,
        p.border, p.accent, solid_preview(buttons.primary.fill.normal, background),
        buttons.primary.label.normal, solid_preview(buttons.default.fill.normal, background),
        buttons.default.label.normal, solid_preview(theme.controls.text_input.bg.normal, background),
        p.success, p.warning, solid_preview(chat["user_bubble"], background), chat["user_body"],
    )
    _PALETTE_CACHE = (theme, colors)
    return colors


class _Canvas:
    """A fixed local viewport, using the same font handles as its parent."""

    def __init__(self, snapshot: PreviewSnapshot, lo: Vec2, width: float,
                 height: float, unit: float, body_font: imgui.Font | None,
                 title_font: imgui.Font | None) -> None:
        self.snapshot = snapshot
        self.dl = imgui.get_window_draw_list()
        self.lo = lo
        self.hi = (lo[0] + width, lo[1] + height)
        self.width, self.height, self.unit = width, height, unit
        self.theme = _THEMES.get(str(snapshot.values["ui_theme"]), DEFAULT_THEME)
        self.colors = _palette(self.theme)
        self.body_font = body_font or imgui.get_font()
        self.title_font = title_font or self.body_font
        self.labels: list[str] = []
        self.rectangles: list[tuple[str, Vec2, Vec2]] = []
        self.bottom = lo[1]
        self.right = lo[0]
        self.pad = 16.0 * unit
        values = snapshot.values
        style = str(values["ui_corner_style"])
        smoothing = 0.0 if style in {"SQUARE", "ROUND"} else float(values["corner_smoothing"])
        self.corner_spec = (smoothing, False, style == "SQUARE")
        self.radius_scale = float(values["corner_radius_scale"])
        self._metrics: dict[tuple[str, float, float, bool], Vec2] = {}

    @property
    def x(self) -> float:
        return self.lo[0] + self.pad

    @property
    def y(self) -> float:
        return self.lo[1] + self.pad

    @property
    def inner_width(self) -> float:
        return max(1.0, self.width - self.pad * 2.0)

    def measure(self, text: str, width: float, size: float = 14.0,
                *, bold: bool = False) -> Vec2:
        font_size = size * self.unit
        width = max(1.0, width)
        key = (text, width, font_size, bold)
        result = self._metrics.get(key)
        if result is None:
            imgui.push_font(self.title_font if bold else self.body_font, font_size)
            try:
                result = tuple(imgui.calc_text_size(text, wrap_width=width))
            finally:
                imgui.pop_font()
            self._metrics[key] = result
        return result

    def text(self, text: str, x: float, y: float, width: float, *, size: float = 14.0,
             bold: bool = False, color: Color | None = None) -> float:
        width = max(1.0, width)
        extent = self.measure(text, width, size, bold=bold)
        self.dl.add_text(self.title_font if bold else self.body_font, size * self.unit,
                         (x, y), imgui.get_color_u32(color or self.colors.text), text, width)
        self.labels.append(text)
        self.bottom = max(self.bottom, y + extent[1])
        self.right = max(self.right, x + extent[0])
        return y + extent[1]

    def box(self, name: str, x: float, y: float, width: float, height: float,
            fill: Color, *, radius: float | None = None, border: Color | None = None,
            thickness: float = 1.0) -> Rect:
        lo, hi = (x, y), (x + max(1.0, width), y + max(1.0, height))
        rounding = ((self.theme.radius.control if radius is None else radius)
                    * self.radius_scale * self.unit)
        if border is not None:
            draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(border), rounding,
                                    target="controls", _spec=self.corner_spec)
            inset = thickness * self.unit
            inside_lo, inside_hi = (lo[0] + inset, lo[1] + inset), (hi[0] - inset, hi[1] - inset)
            if inside_hi[0] > inside_lo[0] and inside_hi[1] > inside_lo[1]:
                draw_smooth_rect_filled(self.dl, inside_lo, inside_hi,
                                        imgui.get_color_u32(fill), max(0.0, rounding - inset),
                                        target="controls", _spec=self.corner_spec)
        else:
            draw_smooth_rect_filled(self.dl, lo, hi, imgui.get_color_u32(fill), rounding,
                                    target="controls", _spec=self.corner_spec)
        self.rectangles.append((name, lo, hi))
        self.bottom, self.right = max(self.bottom, hi[1]), max(self.right, hi[0])
        return lo, hi

    def label_box(self, name: str, label: str, x: float, y: float, width: float,
                  *, fill: Color | None = None, color: Color | None = None,
                  size: float = 16.0, bold: bool = True, min_height: float = 44.0,
                  padding: float = 12.0, radius: float | None = None) -> float:
        pad = padding * self.unit
        text_height = self.measure(label, max(1.0, width - pad * 2), size, bold=bold)[1]
        height = max(min_height * self.unit, text_height + pad * 2)
        self.box(name, x, y, width, height, fill or self.colors.button, radius=radius)
        self.text(label, x + pad, y + (height - text_height) * .5,
                  width - pad * 2, size=size, bold=bold, color=color or self.colors.button_text)
        return y + height

    def note(self, text: str, y: float) -> float:
        return self.text(_T(text), self.x, y, self.inner_width, color=self.colors.muted)


def _action_icon(canvas: _Canvas, kind: int, lo: Vec2, size: float, color: Color) -> None:
    """Small filled glyphs; no font-icon dependency or interactive ownership."""
    dl, packed = canvas.dl, imgui.get_color_u32(color)
    x, y = lo
    if kind == 0:
        dl.add_quad_filled((x + size * .5, y), (x + size, y + size * .25),
                           (x + size * .5, y + size * .5), (x, y + size * .25), packed)
        dl.add_quad_filled((x, y + size * .35), (x + size * .45, y + size * .6),
                           (x + size * .45, y + size), (x, y + size * .75), packed)
        dl.add_quad_filled((x + size * .55, y + size * .6), (x + size, y + size * .35),
                           (x + size, y + size * .75), (x + size * .55, y + size), packed)
    elif kind == 1:
        dl.add_rect_filled((x, y), (x + size, y + size), packed, 3.0 * canvas.unit)
        cutout = imgui.get_color_u32(canvas.colors.accent)
        dl.add_circle_filled((x + size * .7, y + size * .28), size * .12, cutout)
        dl.add_triangle_filled((x + size * .1, y + size * .85),
                              (x + size * .45, y + size * .4),
                              (x + size * .8, y + size * .85), cutout)
    else:
        dl.add_circle_filled((x + size * .5, y + size * .5), size * .5, packed)
        cutout = imgui.get_color_u32(canvas.colors.accent)
        dl.add_line((x + size * .25, y + size * .5), (x + size * .43, y + size * .68), cutout, size * .12)
        dl.add_line((x + size * .43, y + size * .68), (x + size * .77, y + size * .31), cutout, size * .12)


_ACTIONS = ("Inspect the scene", "Edit an image", "Review results")


def _actions(canvas: _Canvas, y: float, *, compact: bool = False) -> float:
    cards = canvas.snapshot.values["card_presentation"] == "CARDS"
    unit, width = canvas.unit, canvas.inner_width
    for index, label in enumerate(_ACTIONS):
        translated = _T(label)
        icon_size = (28.0 if cards else 18.0) * unit
        pad = (12.0 if cards else 10.0) * unit
        text_x = canvas.x + pad + icon_size + 10.0 * unit
        text_width = max(1.0, width - (text_x - canvas.x) - pad)
        text_h = canvas.measure(translated, text_width, 16.0, bold=True)[1]
        height = max((60.0 if cards else 38.0) * unit, text_h + pad * 2)
        fill = canvas.colors.raised if cards else canvas.colors.surface
        canvas.box("action-card" if cards else "action-row", canvas.x, y, width, height,
                   fill, radius=canvas.theme.radius.card if cards else canvas.theme.radius.control_inner)
        _action_icon(canvas, index, (canvas.x + pad, y + (height - icon_size) * .5),
                     icon_size, canvas.colors.text)
        canvas.text(translated, text_x, y + (height - text_h) * .5, text_width,
                    size=16.0, bold=True)
        y += height + (8.0 if cards else 4.0) * unit
    if not compact:
        y = canvas.note("The same three actions. This example does not run them.", y + 4.0 * unit)
    return y


def _conversation(canvas: _Canvas, y: float) -> float:
    y = canvas.text(_T("Agent Mode conversation"), canvas.x, y, canvas.inner_width,
                    size=18.0, bold=True) + 14.0 * canvas.unit
    user_width = max(1.0, canvas.inner_width - 20.0 * canvas.unit)
    y = canvas.label_box("user-message", _T("Help me edit this image."),
                         canvas.x + 20.0 * canvas.unit, y, user_width,
                         fill=canvas.colors.user_bubble, color=canvas.colors.user_text,
                         size=15.0, bold=False) + 12.0 * canvas.unit
    y = canvas.label_box("assistant-message", _T("Your original image is preserved. Choose the next edit."),
                         canvas.x, y, user_width, fill=canvas.colors.surface,
                         color=canvas.colors.text, size=15.0, bold=False) + 16.0 * canvas.unit
    return canvas.label_box("message-input", _T("Describe an edit…"), canvas.x, y,
                             canvas.inner_width, fill=canvas.colors.input,
                             color=canvas.colors.muted, size=14.0, bold=False)


def _image(canvas: _Canvas, y: float) -> float:
    unit, width = canvas.unit, canvas.inner_width
    y = canvas.text(_T("Image workspace"), canvas.x, y, width, size=18.0, bold=True) + 12.0 * unit
    image_h = 130.0 * unit
    lo, hi = canvas.box("image-canvas", canvas.x, y, width, image_h, canvas.colors.raised,
                         radius=canvas.theme.radius.card)
    inset = 16.0 * unit
    # The same small local composition in each theme; image pixels stay fixed.
    canvas.dl.add_rect_filled((lo[0] + inset, lo[1] + inset), (hi[0] - inset, hi[1] - inset),
                              imgui.get_color_u32((.17, .32, .45, 1.0)))
    canvas.dl.add_circle_filled((hi[0] - inset * 2.5, lo[1] + inset * 2.5), 14.0 * unit,
                                imgui.get_color_u32((.92, .74, .16, 1.0)))
    canvas.dl.add_triangle_filled((lo[0] + inset, hi[1] - inset),
                                  (lo[0] + width * .40, lo[1] + image_h * .35),
                                  (lo[0] + width * .74, hi[1] - inset),
                                  imgui.get_color_u32((.32, .53, .51, 1.0)))
    y += image_h + 12.0 * unit
    y = canvas.label_box("selected-layer", _T("Foreground layer"), canvas.x, y, width,
                         fill=canvas.colors.primary, color=canvas.colors.primary_text,
                         size=15.0, min_height=42.0) + 8.0 * unit
    return canvas.label_box("image-property", _T("Opacity · 100%"), canvas.x, y, width,
                             fill=canvas.colors.surface, color=canvas.colors.text,
                             size=14.0, bold=False, min_height=40.0)


def _settings(canvas: _Canvas, y: float, *, density: bool = False) -> float:
    unit, width = canvas.unit, canvas.inner_width
    policy = density_preview(canvas.snapshot, unit=unit)
    profile = policy.density
    y = canvas.text(_T("Settings center"), canvas.x, y, width, size=20.0, bold=True)
    y += (24.0 if profile == "COMPACT" else 36.0) * unit if density else 16.0 * unit
    settings = (("Interface style", option_label("ui_theme", canvas.snapshot.values["ui_theme"])),
                ("Interface sounds", "On" if canvas.snapshot.values["sound_enabled"] else "Off"),
                ("Action presentation", option_label("card_presentation", canvas.snapshot.values["card_presentation"])))
    for index, (label, value) in enumerate(settings):
        padding = policy.horizontal_padding if density else 12.0 * unit
        vertical = policy.vertical_padding if density else 10.0 * unit
        label_h = canvas.measure(_T(label), width - padding * 2, 16.0, bold=True)[1]
        value_h = canvas.measure(_T(value), width - padding * 2, 14.0)[1]
        height = label_h + value_h + 6.0 * unit + vertical * 2
        canvas.box("settings-row-" + str(index), canvas.x, y, width, height,
                   canvas.colors.surface, radius=14.0 if profile == "COMPACT" else 18.0)
        label_end = canvas.text(_T(label), canvas.x + padding, y + vertical,
                                width - padding * 2, size=16.0, bold=True)
        canvas.text(_T(value), canvas.x + padding, label_end + 6.0 * unit,
                    width - padding * 2, color=canvas.colors.muted)
        y += height + (7.0 if profile == "COMPACT" else 12.0) * unit
    return y


def _corners(canvas: _Canvas, y: float) -> float:
    unit, width = canvas.unit, canvas.inner_width
    y = canvas.label_box("corner-button", _T("Apply changes"), canvas.x, y, width,
                         fill=canvas.colors.primary, color=canvas.colors.primary_text,
                         min_height=64.0) + 16.0 * unit
    y = canvas.label_box("corner-input", _T("Name this image…"), canvas.x, y, width,
                         fill=canvas.colors.input, color=canvas.colors.text,
                         min_height=64.0, bold=False) + 16.0 * unit
    return canvas.label_box("corner-card", _T("A card uses the same corner policy."),
                             canvas.x, y, width, fill=canvas.colors.surface,
                             color=canvas.colors.text, min_height=96.0,
                             radius=canvas.theme.radius.card)


def _scale(canvas: _Canvas, y: float, automatic_percent: float, view_scale: float) -> float:
    policy = scale_preview(canvas.snapshot, automatic_percent=automatic_percent, view_scale=view_scale)
    factor = policy.ratio
    unit, width = canvas.unit, canvas.inner_width
    y = canvas.text(_T("Fixed viewport"), canvas.x, y, width, size=14.0,
                    color=canvas.colors.muted) + 12.0 * unit
    # Only the sample controls grow. The viewport and padding do not fit-to-size.
    y = canvas.text(_T("Image editor"), canvas.x, y, width,
                    size=18.0 * factor, bold=True) + 16.0 * unit * factor
    y = canvas.label_box("scale-button", _T("Apply changes"), canvas.x, y,
                         max(width, 180.0 * unit * factor),
                         fill=canvas.colors.primary, color=canvas.colors.primary_text,
                         size=16.0 * factor, min_height=48.0 * factor,
                         padding=12.0 * factor, radius=canvas.theme.radius.control * factor)
    y += 16.0 * unit * factor
    return canvas.label_box("scale-input", _T("Name this image…"), canvas.x, y,
                             max(width, 200.0 * unit * factor),
                             fill=canvas.colors.input, color=canvas.colors.text,
                             size=14.0 * factor, min_height=48.0 * factor,
                             padding=12.0 * factor, bold=False,
                             radius=canvas.theme.radius.control * factor)


def _profession(canvas: _Canvas, y: float) -> float:
    unit, width = canvas.unit, canvas.inner_width
    recommendation = canvas.snapshot.recommendation
    y = canvas.text(_T("Recommendation only"), canvas.x, y, width, size=18.0, bold=True) + 12.0 * unit
    if not recommendation or recommendation not in DIRECTION_PRESETS:
        return canvas.note("No profession recommendation. Your choices remain unchanged.", y)
    y = canvas.label_box("profession-recommendation", _T(option_label("customization_direction", recommendation)),
                         canvas.x, y, width, fill=canvas.colors.surface,
                         color=canvas.colors.text) + 12.0 * unit
    # A starting point sets look and tone only; the mode stays its own choice.
    for key in ("ui_theme", "card_presentation"):
        y = canvas.text(_T(option_label(key, DIRECTION_PRESETS[recommendation][key])),
                        canvas.x + 10.0 * unit, y, width - 10.0 * unit,
                        size=15.0) + 10.0 * unit
    return canvas.note("This suggestion does not change your selected theme or Agent.", y + 6.0 * unit)


def _assistant(canvas: _Canvas, y: float, *, compact: bool = False) -> float:
    unit, width = canvas.unit, canvas.inner_width
    policy = assistant_preview(canvas.snapshot)
    # The real activity surface always retains task/approval access. Quiet only
    # restrains its presentation; expressive adds the personality treatment.
    labels = ("Processing",) if compact else ("Idle", "Processing", "Complete")
    for index, label in enumerate(labels):
        playful = policy.expressive
        title = _T("Tasks") if label == "Idle" and policy.quiet else _T(label)
        welcome = _T("Ready when you need help") if label == "Idle" and policy.welcome_visible else ""
        pad = 12.0 * unit
        icon_space = 38.0 * unit if playful else 0.0
        text_width = max(1.0, width - pad * 2 - icon_space)
        text_h = canvas.measure(title, text_width, 16.0, bold=not policy.quiet)[1]
        welcome_h = canvas.measure(welcome, text_width)[1] + 6.0 * unit if welcome else 0.0
        height = max((64.0 if playful else 44.0) * unit, text_h + welcome_h + pad * 2)
        fill = canvas.colors.raised if playful else canvas.colors.surface
        canvas.box("assistant-" + label.lower(), canvas.x, y, width, height, fill)
        if playful:
            _action_icon(canvas, 2 if index == 2 else 0, (canvas.x + pad, y + (height - 26.0 * unit) * .5),
                         26.0 * unit, canvas.colors.text)
        text_end = canvas.text(title, canvas.x + pad + icon_space,
                               y + (height - text_h - welcome_h) * .5,
                               text_width, size=16.0, bold=not policy.quiet)
        if welcome:
            canvas.text(welcome, canvas.x + pad + icon_space, text_end + 6.0 * unit,
                        text_width, color=canvas.colors.muted)
        y += height + 10.0 * unit
    if not compact:
        y = canvas.label_box("approval-entry", _T("Tasks · approvals · errors"), canvas.x, y,
                             width, fill=canvas.colors.button, size=14.0, bold=False)
    return y


def _suggestions(canvas: _Canvas, y: float, *, compact: bool = False) -> float:
    unit, width = canvas.unit, canvas.inner_width
    policy = suggestion_preview(canvas.snapshot)
    if not compact:
        y = canvas.label_box("suggestion-reply", _T("The image layers are ready for review."),
                             canvas.x, y, width, fill=canvas.colors.surface,
                             color=canvas.colors.text, bold=False, size=15.0) + 14.0 * unit
    if not policy.offered:
        return canvas.label_box("manual-suggestions", _T("Show suggestions"), canvas.x, y,
                                 width, fill=canvas.colors.button, size=14.0)
    y = canvas.label_box("suggested-action", _T("Review the layers"), canvas.x, y,
                         width, fill=canvas.colors.primary, color=canvas.colors.primary_text,
                         size=14.0)
    if not compact:
        y = canvas.note("Shown when relevant to this example.", y + 12.0 * unit)
        y = canvas.label_box("reply-without-suggestions", _T("No next step was suggested in this reply."),
                             canvas.x, y + 14.0 * unit, width, fill=canvas.colors.surface,
                             color=canvas.colors.text, size=14.0, bold=False) + 10.0 * unit
        fallback = suggestion_preview(canvas.snapshot, has_model_suggestions=False)
        if fallback.offered:
            y = canvas.label_box("fallback-action", _T("Review results"), canvas.x, y, width,
                                 fill=canvas.colors.button, color=canvas.colors.button_text, size=14.0)
            y = canvas.note("A safe follow-up is offered when one is available.", y + 10.0 * unit)
        else:
            y = canvas.note("No automatic suggestion for this reply.", y)
    return y


def _direction(canvas: _Canvas, y: float) -> float:
    y = _assistant(canvas, y, compact=True) + 2.0 * canvas.unit
    y = _actions(canvas, y, compact=True) + 6.0 * canvas.unit
    return _suggestions(canvas, y, compact=True)


def _effects(canvas: _Canvas, y: float, elapsed: float | None) -> float:
    # Read the production budget table through the immutable policy helper.
    policy = effects_preview(canvas.snapshot)
    budget = policy.budget
    unit, width = canvas.unit, canvas.inner_width
    enabled = not policy.reduced_motion
    angle = -pi * .5
    if elapsed is not None and not policy.activity_reduced_motion and 0.0 <= elapsed < .75:
        sampled = floor(elapsed * budget.animation_fps) / budget.animation_fps
        angle = sampled * 2.2
    label = _T("Task activity indicator")
    label_width = max(1.0, width - 68.0 * unit)
    text_h = canvas.measure(label, label_width, 16.0, bold=True)[1]
    height = max(64.0 * unit, text_h + 24.0 * unit)
    canvas.box("effect-activity", canvas.x, y, width, height, canvas.colors.surface)
    center, radius = (canvas.x + 30.0 * unit, y + height * .5), 16.0 * unit
    canvas.dl.add_circle_filled(center, radius, imgui.get_color_u32(canvas.colors.raised))
    # activity_island_view._thumbnail uses this same bounded orbit. It denotes
    # activity, never a percentage; the demo has a finite host-owned lifetime.
    dot = (center[0] + cos(angle) * (radius - unit), center[1] + sin(angle) * (radius - unit))
    canvas.dl.add_circle_filled(dot, 2.5 * unit, imgui.get_color_u32(canvas.colors.accent))
    canvas.text(label, canvas.x + 56.0 * unit, y + (height - text_h) * .5,
                label_width, size=16.0, bold=True)
    y += height + 16.0 * unit
    automatic = policy.automatic_video
    y = canvas.label_box("effect-thumbnail", _T("Automatic thumbnail preview") if automatic else _T("Manual thumbnail preview"),
                         canvas.x, y, width, fill=canvas.colors.surface,
                         color=canvas.colors.text, size=15.0) + 14.0 * unit
    for label in (
        _T("Animation sampling limit: {fps} fps").format(fps=budget.animation_fps if enabled else 0),
        _T("Thumbnail display limit: {size} px").format(size=budget.thumbnail_dimension),
        _T("Display cache limit: {size} MiB").format(size=budget.texture_cache_bytes // (1024 * 1024)),
    ):
        y = canvas.text(label, canvas.x, y, width, color=canvas.colors.muted) + 9.0 * unit
    return y


def _audio(canvas: _Canvas, y: float, scene: str, *, operation_confirmation_pending: bool = False) -> float:
    values, unit, width = canvas.snapshot.values, canvas.unit, canvas.inner_width
    if scene in {"narration", "voice", "frequency"}:
        return _narration(canvas, y, scene)
    policy = audio_policy(canvas.snapshot)
    completion = canvas.snapshot.focused_key in {"activity_narration_completion_sound", "activity_narration_completion_volume"}
    enabled = policy.completion_allowed if completion else policy.task_allowed if scene == "task_audio" else policy.operation_allowed
    reason = policy.completion_reason if completion else policy.task_reason if scene == "task_audio" else policy.operation_reason
    labels = ("Completion chime",) if completion else ("Task completed", "Needs attention") if scene == "task_audio" else ("Interface click",)
    pending = operation_confirmation_pending and not completion and scene != "task_audio"
    for label in labels:
        y = canvas.label_box("audio-event", _T(label), canvas.x, y, width,
                             fill=canvas.colors.surface, color=canvas.colors.text) + 10.0 * unit
        status = "Interface sounds will be enabled" if pending else "Sound enabled" if enabled else "Silent feedback"
        y = canvas.text(_T(status), canvas.x, y,
                        width, color=canvas.colors.muted) + 14.0 * unit
    gain = policy.completion_gain if completion else policy.operation_gain
    y = canvas.text(_T("Sound gain: {gain}%").format(gain=round(gain * 100)),
                    canvas.x, y, width, size=18.0, bold=True) + 10.0 * unit
    bar_height = 8.0 * unit
    canvas.box("volume-track", canvas.x, y, width, bar_height, canvas.colors.raised, radius=4.0)
    if gain > 0.0:
        canvas.box("volume-level", canvas.x, y, width * min(1.0, gain / (1.0 if completion else 5.0)), bar_height,
                   canvas.colors.accent, radius=4.0)
    y += bar_height + 16.0 * unit
    if pending:
        y = canvas.note("Continue to confirm this selection and hear interface sounds.", y) + 10.0 * unit
    elif reason:
        y = canvas.note(reason, y) + 10.0 * unit
    return canvas.note("Sound follows your selected switches and volume.", y)


def _narration(canvas: _Canvas, y: float, scene: str) -> float:
    values, unit, width = canvas.snapshot.values, canvas.unit, canvas.inner_width
    policy = narration_preview(canvas.snapshot)
    mode = policy.mode
    if not policy.enabled:
        y = canvas.label_box("task-record", _T("Task record · image ready"), canvas.x, y, width,
                             fill=canvas.colors.surface, color=canvas.colors.text, size=15.0)
    elif mode == "STATUS":
        y = canvas.label_box("compact-status", _T("Image ready"), canvas.x, y, width,
                             fill=canvas.colors.surface, color=canvas.colors.text, size=15.0)
    else:
        if mode == "IMMERSIVE":
            y = canvas.text(_T("Complete"), canvas.x, y, width, size=18.0, bold=True) + 10.0 * unit
        y = canvas.label_box("narration-bubble", _T("Your image is ready to review."), canvas.x, y, width,
                             fill=canvas.colors.raised if mode == "IMMERSIVE" else canvas.colors.surface,
                             color=canvas.colors.text, size=16.0, bold=mode == "IMMERSIVE")
    y += 16.0 * unit
    if scene == "frequency":
        # Event admission is supplied by the production policy model below.
        for event in policy.events:
            label = _T(event.label)
            state = _T("Subtitle and voice") if event.speech else _T("Subtitle") if event.subtitle else _T("Task record")
            if event.completion:
                state += " · " + _T("Completion chime")
            y = canvas.text(label + " · " + state, canvas.x, y, width, size=14.0) + 12.0 * unit
    else:
        voice_mode = str(values["activity_narration_sound_mode"])
        label = {"OFF": "Silent subtitles", "SHORT": "Short character phrases", "FULL": "Full character phrases"}[voice_mode]
        y = canvas.text(_T(label), canvas.x, y, width, color=canvas.colors.muted) + 10.0 * unit
        audio = audio_policy(canvas.snapshot)
        if audio.speech_reason:
            y = canvas.note(audio.speech_reason, y)
        elif scene == "voice":
            y = canvas.note("Local character syllables accompany subtitles; they are not spoken text.", y)
        if scene == "voice":
            y = canvas.text(_T("Voice gain: {gain}%").format(gain=round(audio.speech_gain * 100)),
                            canvas.x, y + 10.0 * unit, width, size=16.0, bold=True)
    return y


def draw_preview_scene(snapshot: PreviewSnapshot, key: str, width: float, height: float,
                       unit: float, *, body_font: imgui.Font | None = None,
                       title_font: imgui.Font | None = None,
                       sample: str = "conversation", animation_elapsed: float | None = None,
                       automatic_scale_percent: float = 100.0,
                       view_scale: float = 1.0, operation_confirmation_pending: bool = False) -> SceneResult:
    """Paint one example at the cursor; the caller owns layout reservation.

    ``animation_elapsed`` is only supplied after an explicit demonstration click.
    It cannot cause playback. The stable clip is deliberately independent of
    font size, content height, elapsed time or the selected preference value.
    """
    lo = tuple(imgui.get_cursor_screen_pos())
    canvas = _Canvas(snapshot, lo, max(1.0, width), max(1.0, height), max(.01, unit),
                     body_font, title_font)
    canvas.dl.push_clip_rect(canvas.lo, canvas.hi, True)
    try:
        canvas.dl.add_rect_filled(canvas.lo, canvas.hi, imgui.get_color_u32(canvas.colors.background))
        scene, y = snapshot.scene, canvas.y
        if scene == "profession":
            _profession(canvas, y)
        elif scene == "direction":
            _direction(canvas, y)
        elif scene == "assistant":
            _assistant(canvas, y)
        elif scene == "suggestions":
            _suggestions(canvas, y)
        elif scene == "cards":
            _actions(canvas, y)
        elif scene == "corners":
            _corners(canvas, y)
        elif scene == "scale":
            _scale(canvas, y, automatic_scale_percent, view_scale)
        elif scene == "density":
            _settings(canvas, y, density=True)
        elif scene == "effects":
            _effects(canvas, y, animation_elapsed)
        elif scene in {"operation_audio", "task_audio", "volume", "narration", "voice", "frequency"}:
            _audio(canvas, y, scene, operation_confirmation_pending=operation_confirmation_pending)
        elif sample == "image":
            _image(canvas, y)
        elif sample == "settings":
            _settings(canvas, y)
        else:
            _conversation(canvas, y)
    finally:
        canvas.dl.pop_clip_rect()
    return SceneResult(snapshot.scene, (canvas.lo, canvas.hi), canvas.bottom,
                       canvas.bottom > canvas.hi[1] or canvas.right > canvas.hi[0],
                       tuple(canvas.labels), tuple(canvas.rectangles))
