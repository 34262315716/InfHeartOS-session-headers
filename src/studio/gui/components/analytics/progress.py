"""Reusable task progress and status presentation with explicit action results."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from slimgui import imgui

from .....i18n import _T
from .common import ComponentCanvas, Rect


ProgressStatus = Literal["running", "paused", "done", "failed", "queued"]
StepStatus = Literal["pending", "complete", "current"]


@dataclass(frozen=True)
class ProgressStep:
    label: str
    status: StepStatus = "pending"


@dataclass(frozen=True)
class ProgressSpec:
    title: str
    subtitle: str
    value: float
    status: ProgressStatus = "running"
    steps: tuple[ProgressStep, ...] = ()
    caption: str = ""
    action_label: str = ""
    action: str = "toggle"


@dataclass(frozen=True)
class ProgressResult:
    action: str | None = None
    retry: bool = False


_STATUS_COLORS = {
    "running": "accent", "paused": "warning", "done": "chart",
    "failed": "danger", "queued": "purple",
}
_STATUS_GLYPHS = {
    "running": "loader", "paused": "pause", "done": "check",
    "failed": "warning", "queued": "clock",
}
_STATUS_LABELS = {
    "running": 'Running', "paused": 'Paused', "done": 'Completed',
    "failed": 'Failed', "queued": 'Queued',
}


class StatusBadge:
    """Non-interactive semantic status; never consumes an ignored button event."""

    @staticmethod
    def width(canvas: ComponentCanvas, label: str, *, glyph: bool = True) -> float:
        return canvas.measure(label, 11.0)[0] + (31.0 if glyph else 16.0) * canvas.unit

    @staticmethod
    def draw(
        canvas: ComponentCanvas, rect: Rect, label: str, tone: str, *, glyph: str = "",
    ) -> None:
        u = canvas.unit
        color_key = f"status_{tone}_text" if tone in _STATUS_COLORS else (tone if tone in canvas.colors else "muted")
        color = canvas.colors[color_key]
        tint = canvas.colors[f"status_{tone}_bg"] if tone in _STATUS_COLORS else (color[0], color[1], color[2], 0.17)
        canvas.dl.add_rect_filled(rect.pmin, rect.pmax, imgui.get_color_u32(tint), 8.0 * u)
        icon = glyph or _STATUS_GLYPHS.get(tone, "")
        offset = 8.0 * u
        if icon:
            canvas.glyph(icon, Rect(rect.x + offset, rect.y + (rect.h - 12.0 * u) * 0.5,
                                   12.0 * u, 12.0 * u), color_key)
            offset += 17.0 * u
        canvas.text(Rect(rect.x + offset, rect.y, max(0.0, rect.w - offset - 6.0 * u), rect.h),
                    label, 11.0, color_key)


class TaskProgress:
    """Pure presentation. Pause/resume is a result for the owning workflow to apply."""

    @staticmethod
    def height(canvas: ComponentCanvas, width: float, *, compact: bool = False) -> float:
        if compact:
            return (68.0 if width >= 420.0 * canvas.unit else 108.0) * canvas.unit
        return 240.0 * canvas.unit

    @staticmethod
    def _ring(canvas: ComponentCanvas, rect: Rect, spec: ProgressSpec, *, compact: bool) -> None:
        u = canvas.unit
        value = min(1.0, max(0.0, spec.value)) if math.isfinite(spec.value) else 0.0
        center = (rect.x + rect.w * 0.5, rect.y + rect.h * 0.5)
        thickness = (3.0 if compact else 6.0) * u
        radius = max(0.0, min(rect.w, rect.h) * 0.5 - thickness * 0.5)
        canvas.dl.add_circle(center, radius, imgui.get_color_u32(canvas.colors["grid"]),
                             64, thickness)
        if value > 0.0 and radius > 0.0:
            count = max(4, math.ceil(64 * value))
            points = tuple((center[0] + math.cos(-math.pi * 0.5 + 2.0 * math.pi * value * i / count) * radius,
                            center[1] + math.sin(-math.pi * 0.5 + 2.0 * math.pi * value * i / count) * radius)
                           for i in range(count + 1))
            color_key = "danger" if spec.status == "failed" else "accent"
            canvas.dl.add_polyline(points, imgui.get_color_u32(canvas.colors[color_key]),
                                   imgui.DrawFlags.NONE, thickness=thickness)
        label = f"{round(value * 100):d}%"
        canvas.text(Rect(rect.x, rect.y + (0.0 if compact else 17.0 * u), rect.w,
                         rect.h if compact else 29.0 * u), label,
                    11.0 if compact else 22.0, align=(0.5, 0.5))
        if not compact:
            state_label = _T('Paused') if spec.status == "paused" else _T('Processing')
            if spec.status in {"done", "failed", "queued"}:
                state_label = _T(_STATUS_LABELS[spec.status])
            canvas.text(Rect(rect.x, rect.y + 49.0 * u, rect.w, 14.0 * u),
                        state_label, 10.0, "muted", (0.5, 0.5))

    @staticmethod
    def draw(
        canvas: ComponentCanvas,
        ident: str,
        rect: Rect,
        spec: ProgressSpec,
        phase: str = "ready",
        *,
        compact: bool = False,
    ) -> ProgressResult:
        canvas.record(ident, rect)
        if phase != "ready":
            return ProgressResult(retry=canvas.state(ident, rect, phase))
        canvas.box(rect, "surface")
        u = canvas.unit
        pad = (14.0 if compact else 16.0) * u
        status_label = _T(_STATUS_LABELS[spec.status])
        status_w = StatusBadge.width(canvas, status_label)
        action_label = spec.action_label or (_T('Resume Task') if spec.status == "paused" else _T('Pause Task'))
        action_w = max(101.0 * u, canvas.measure(action_label, 11.0)[0] + 41.0 * u)
        show_action = bool(spec.action) and (spec.status in {"running", "paused"} or bool(spec.action_label))
        action_rect = Rect(rect.right - pad - action_w, rect.bottom - pad - 34.0 * u,
                           action_w, 34.0 * u)
        if compact:
            wrap = rect.w < 420.0 * u
            ring_rect = Rect(rect.x + pad, rect.y + 14.0 * u, 37.0 * u, 37.0 * u)
            name_x = ring_rect.right + 10.0 * u
            if wrap:
                status_rect = Rect(rect.x + pad, rect.bottom - pad - 24.0 * u, status_w, 24.0 * u)
                title_right = rect.right - pad
            else:
                action_rect = Rect(action_rect.x, rect.y + (rect.h - 34.0 * u) * 0.5,
                                   action_w, 34.0 * u)
                status_right = (action_rect.x - 15.0 * u) if show_action else rect.right - pad
                status_rect = Rect(status_right - status_w, rect.y + (rect.h - 24.0 * u) * 0.5,
                                   status_w, 24.0 * u)
                title_right = status_rect.x - 15.0 * u
            TaskProgress._ring(canvas, ring_rect, spec, compact=True)
            canvas.record(f"{ident}/ring", ring_rect)
            canvas.text(Rect(name_x, ring_rect.y, max(0.0, title_right - name_x), 19.0 * u),
                        spec.title, 12.0)
            canvas.text(Rect(name_x, ring_rect.y + 19.0 * u, max(0.0, title_right - name_x), 17.0 * u),
                        spec.subtitle, 10.0, "muted")
        else:
            canvas.text(Rect(rect.x + pad, rect.y + 14.0 * u, 90.0 * u, 24.0 * u),
                        _T('Current Task'), 10.0, "muted")
            status_rect = Rect(rect.right - pad - status_w, rect.y + 14.0 * u, status_w, 24.0 * u)
            ring_rect = Rect(rect.x + pad, rect.y + 55.0 * u, 82.0 * u, 82.0 * u)
            TaskProgress._ring(canvas, ring_rect, spec, compact=False)
            canvas.record(f"{ident}/ring", ring_rect)
            name_x = ring_rect.right + 17.0 * u
            canvas.text(Rect(name_x, ring_rect.y + 17.0 * u, max(0.0, rect.right - pad - name_x), 28.0 * u),
                        spec.title, 16.0)
            canvas.text(Rect(name_x, ring_rect.y + 48.0 * u, max(0.0, rect.right - pad - name_x), 18.0 * u),
                        spec.subtitle, 11.0, "muted")
            if spec.steps:
                step_w = (rect.w - 2.0 * pad) / len(spec.steps)
                for index, step in enumerate(spec.steps):
                    x = rect.x + pad + index * step_w
                    center = (x + 3.0 * u, rect.y + 161.0 * u)
                    key = "accent" if step.status in {"complete", "current"} else "muted"
                    if step.status == "current":
                        color = canvas.colors["accent"]
                        canvas.dl.add_circle_filled(center, 5.5 * u,
                                                  imgui.get_color_u32((*color[:3], 0.18)))
                    canvas.dl.add_circle_filled(center, 2.5 * u, imgui.get_color_u32(canvas.colors[key]))
                    canvas.text(Rect(x + 10.0 * u, rect.y + 151.0 * u, step_w - 13.0 * u, 20.0 * u),
                                step.label, 11.0, "text" if step.status == "current" else "muted")
            line_y = rect.bottom - 62.0 * u
            canvas.dl.add_line((rect.x + pad, line_y), (rect.right - pad, line_y),
                               imgui.get_color_u32(canvas.colors["grid"]), u)
            caption_right = action_rect.x - 10.0 * u if show_action else rect.right - pad
            canvas.text(Rect(rect.x + pad, action_rect.y, max(0.0, caption_right - rect.x - pad), action_rect.h),
                        spec.caption, 11.0, "muted")
        canvas.record(f"{ident}/status", status_rect)
        StatusBadge.draw(canvas, status_rect, status_label, spec.status)
        if show_action:
            pressed = canvas.button(f"{ident}/action", action_rect, "")
            glyph = "play" if spec.status == "paused" else "pause"
            canvas.glyph(glyph, Rect(action_rect.x + 11.0 * u, action_rect.y + 10.0 * u, 14.0 * u, 14.0 * u))
            canvas.text(Rect(action_rect.x + 30.0 * u, action_rect.y, action_rect.w - 39.0 * u, action_rect.h),
                        action_label, 11.0)
            if pressed:
                return ProgressResult(action=spec.action)
        return ProgressResult()
