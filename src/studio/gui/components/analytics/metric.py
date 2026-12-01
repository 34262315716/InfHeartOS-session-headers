"""A caller-owned metric rendered with the analytics component visual contract."""

from __future__ import annotations

from dataclasses import dataclass

from .common import ComponentCanvas, Rect


@dataclass(frozen=True)
class MetricSpec:
    """Display-ready content; formatting and data ownership remain with the caller."""

    label: str
    value: str
    unit: str = ""
    footnote: str = ""
    delta: str = ""
    glyph: str = "check"


class MetricCard:
    """The same card may stand alone or join a caller-painted metric strip."""

    @staticmethod
    def height(canvas: ComponentCanvas, *, large: bool = False) -> float:
        return (188.0 if large else 110.0) * canvas.unit

    @staticmethod
    def draw(
        canvas: ComponentCanvas,
        ident: str,
        rect: Rect,
        spec: MetricSpec,
        phase: str = "ready",
        *,
        framed: bool = True,
        large: bool = False,
    ) -> bool:
        """Render a metric and report whether its failure-state retry was chosen."""
        canvas.record(ident, rect)
        if phase != "ready":
            return canvas.state(ident, rect, phase)
        if framed:
            canvas.box(rect, "surface")

        u = canvas.unit
        narrow = rect.w < 180.0 * u
        pad = (9.0 if narrow else 17.0) * u
        body_h = (104.0 if large else 84.0) * u
        top = rect.y + max(12.0 * u, (rect.h - body_h) * 0.5)
        label_h = 20.0 * u
        icon_w = 17.0 * u
        value_size = 40.0 if large else (22.0 if narrow else 27.0)
        value_h = (62.0 if large else 41.0) * u
        label_width = rect.w - 2.0 * pad - (0.0 if narrow else 25.0 * u)
        canvas.text(Rect(rect.x + pad, top, label_width, label_h), spec.label,
                    10.0 if narrow else 12.0, "muted")
        if spec.glyph and not narrow:
            canvas.glyph(spec.glyph,
                         Rect(rect.right - pad - icon_w, top + u, icon_w, icon_w))

        value_y = top + label_h
        canvas.text(Rect(rect.x + pad, value_y, rect.w - 2.0 * pad, value_h),
                    spec.value, value_size)
        if spec.unit:
            value_width = canvas.measure(spec.value, value_size)[0]
            unit_x = rect.x + pad + value_width + 5.0 * u
            unit_h = 18.0 * u
            unit_y = value_y + value_h * 0.5 + (value_size - 12.0) * u * 0.35 - unit_h * 0.5
            canvas.text(Rect(unit_x, unit_y, max(0.0, rect.right - pad - unit_x), unit_h),
                        spec.unit, 10.0 if narrow else 12.0, "muted")

        foot_y = value_y + value_h
        foot_h = 18.0 * u
        text_x = rect.x + pad
        if spec.delta:
            delta_width = min(canvas.measure(spec.delta, 11.0)[0], rect.w - 2.0 * pad)
            canvas.text(Rect(text_x, foot_y, delta_width, foot_h), spec.delta, 11.0, "accent")
            text_x += delta_width + 6.0 * u
        if spec.footnote and (not narrow or not spec.delta):
            canvas.text(Rect(text_x, foot_y, max(0.0, rect.right - pad - text_x), foot_h),
                        spec.footnote, 10.0 if narrow else 11.0, "muted")
        return False
