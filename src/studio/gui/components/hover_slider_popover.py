"""A slider popover that opens while its trigger is hovered.

The caller draws the trigger (usually an icon button) and passes its rect and
hover state; ``HoverSliderPopover`` opens a native popup above it, centered on it, holding
an optional muted hint and one ``Drag`` slider below it. The popup stays open while the
pointer is over the trigger, the popup, or the gap between them, and while the
slider is being dragged; otherwise it closes. The gallery calls the same
renderer with a demo spec.

Use::

    popover = HoverSliderPopover("##ThumbSize")
    clicked = IconButton(style, "##ThumbSizeButton").render(icon)
    result = popover.render(
        imgui.get_item_rect_min(), imgui.get_item_rect_max(), imgui.is_item_hovered(),
        HoverSliderSpec(value=size, minimum=60, maximum=200, label="Size", hint="..."),
    )
    if result.changed:
        size = result.value
"""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ..app.themes import get_theme
from ..controls import Drag, drag_style

Point = tuple[float, float]
Rect = tuple[Point, Point]

# Popup width in em of the current font: room for the slider and a two-line hint.
_WIDTH_EM = 16.0
# Pointer slack around the popup before it closes, in em.
_CLOSE_MARGIN_EM = 0.6
_GAP = 4.0
_TRANSPARENT = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class HoverSliderSpec:
    """Slider value and localized texts; an empty ``hint`` hides the note."""
    value: float
    minimum: float
    maximum: float
    label: str = ""
    hint: str = ""
    step: float = 1.0
    fmt: str = "%d"
    reset_value: float | None = None


@dataclass(frozen=True)
class HoverSliderResult:
    changed: bool = False
    value: float = 0.0
    open: bool = False
    popup_rect: Rect | None = None


def _inside(rect: Rect, position: Point, margin: float = 0.0) -> bool:
    (x1, y1), (x2, y2) = rect
    x, y = position
    return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin


def _bridge(trigger: Rect, popup: Rect) -> Rect:
    """The strip between trigger and popup, so crossing the gap keeps it open."""
    (tx1, ty1), (tx2, ty2) = trigger
    (px1, py1), (px2, py2) = popup
    x1, x2 = max(tx1, px1), min(tx2, px2)
    if py1 >= ty2:
        return (x1, ty2), (x2, py1)
    return (x1, py2), (x2, ty1)


def keep_open(trigger: Rect, popup: Rect | None, position: Point, *, margin: float, dragging: bool) -> bool:
    """Whether the hover popover should stay open for this pointer position."""
    if dragging or _inside(trigger, position):
        return True
    if popup is None:
        return False
    return _inside(popup, position, margin) or _inside(_bridge(trigger, popup), position, margin)


class HoverSliderPopover:
    """Hover-opened native popup with one slider; owns its open state and rect."""

    __slots__ = ("_ident", "_drag", "_popup_rect")

    def __init__(self, ident: str):
        self._ident = ident
        self._drag = Drag(drag_style(), f"{ident}##slider")
        self._popup_rect: Rect | None = None

    @property
    def popup_rect(self) -> Rect | None:
        """Last visible popup bounds in screen space."""
        return self._popup_rect

    def popup_hit_test(self, position: Point) -> bool:
        rect = self._popup_rect
        return rect is not None and _inside(rect, position)

    def render(self, trigger_min: Point, trigger_max: Point, trigger_hovered: bool,
               spec: HoverSliderSpec) -> HoverSliderResult:
        popup_id = f"{self._ident}##popover"
        trigger = (tuple(trigger_min), tuple(trigger_max))
        is_open = imgui.is_popup_open(popup_id)
        if not is_open:
            # Never pop open under a held button (dragging across the header, a
            # grid resize gesture) — only on a plain hover.
            if not trigger_hovered or imgui.is_any_mouse_down():
                self._popup_rect = None
                return HoverSliderResult(value=spec.value)
            imgui.open_popup(popup_id)

        theme = get_theme()
        dropdown = theme.controls.dropdown
        stroke = dropdown.popup_stroke
        em = imgui.get_font_size()
        style = imgui.get_style()
        pad_x, pad_y = style.window_padding
        width = em * _WIDTH_EM
        vp = imgui.get_main_viewport()
        width = min(width, max(1.0, vp.work_size[0] - 2 * _GAP))
        slider_h = max(24.0, em + style.frame_padding[1] * 2)
        inner_w = width - pad_x * 2
        hint_h = 0.0
        if spec.hint:
            hint_h = imgui.calc_text_size(spec.hint, wrap_width=inner_w)[1] + style.item_spacing[1]
        est_h = slider_h + hint_h + pad_y * 2
        imgui.set_next_window_pos(popover_pos(trigger, (width, est_h), (tuple(vp.work_pos), tuple(vp.work_size))))
        imgui.set_next_window_size((width, 0.0))

        imgui.push_style_var(imgui.StyleVar.POPUP_BORDER_SIZE, stroke.thickness or 0.0)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_color(imgui.Col.POPUP_BG, dropdown.popup_bg)
        imgui.push_style_color(imgui.Col.BORDER, stroke.outer or _TRANSPARENT)
        changed, value = False, spec.value
        visible = imgui.begin_popup(popup_id, imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SAVED_SETTINGS)
        imgui.pop_style_color(2)
        imgui.pop_style_var(2)
        if not visible:
            self._popup_rect = None
            return HoverSliderResult(value=spec.value)
        try:
            if spec.hint:
                imgui.push_text_wrap_pos(0.0)
                imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
                imgui.text_wrapped(spec.hint)
                imgui.pop_style_color()
                imgui.pop_text_wrap_pos()
            changed, value = self._drag.size(-1, slider_h).range(spec.minimum, spec.maximum).speed(
                spec.step).fmt(spec.fmt).text(spec.label).reset_to(spec.reset_value).render(spec.value)
            dragging = imgui.is_item_active()
            pos = tuple(imgui.get_window_pos())
            size = tuple(imgui.get_window_size())
            popup = (pos, (pos[0] + size[0], pos[1] + size[1]))
            self._popup_rect = popup
            mouse = tuple(imgui.get_mouse_pos())
            if not keep_open(trigger, popup, mouse, margin=em * _CLOSE_MARGIN_EM, dragging=dragging):
                imgui.close_current_popup()
                self._popup_rect = None
        finally:
            imgui.end_popup()
        return HoverSliderResult(changed=changed, value=value, open=self._popup_rect is not None,
                                 popup_rect=self._popup_rect)


def popover_pos(trigger: Rect, size: Point, work: Rect, gap: float = _GAP) -> Point:
    """Centered on the trigger, above it so the content below (thumbnails) stays visible.

    Falls back to below when the work area has no room above; x is clamped into
    the work area. ``work`` is (work_pos, work_size).
    """
    (tx1, ty1), (tx2, ty2) = trigger
    (wx, wy), (ww, wh) = work
    w, h = size
    x = max(wx, min((tx1 + tx2 - w) * 0.5, wx + ww - w))
    above = ty1 - gap - h
    if above >= wy:
        return (x, above)
    return (x, max(wy, min(ty2 + gap, wy + wh - h)))
