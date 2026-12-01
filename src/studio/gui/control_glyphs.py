"""Small linear control glyphs with a common 24-unit drawing viewport.

No texture lookup is needed, so visible bounds and line weight stay consistent
between the header and object controls at every display scale.
"""
from __future__ import annotations

from slimgui import imgui


CONTROL_GLYPHS = frozenset({"scene", "panels", "components", "runtime", "exit", "focus", "drag", "actions", "portal", "more", "display", "tasks",
                          "pulse", "compress", "commentary", "commentary_paused", "plus", "chart", "check", "gem", "timer",
                          "pause", "play", "loader", "warning", "clock", "image", "sparkles", "box",
                          "workflow", "chevron_down", "chevron_up", "arrow_up", "arrow_down", "sort", "close", "inbox",
                          "tick", "edit", "send", "refresh", "lightbulb", "bug", "archive", "mail-open",
                          "step_back", "step_forward"})


def draw_control_glyph(
    dl: imgui.DrawList, symbol: str, lo: tuple[float, float], hi: tuple[float, float],
    color: int | tuple[float, float, float, float], *,
    icon_size: float | None = None, thickness: float | None = None,
    accent_color: int | tuple[float, float, float, float] | None = None,
) -> None:
    """Center one linear glyph in ``lo``/``hi``; color accepts RGBA or packed u32.

    A 40-unit button gets a 24-unit icon viewport by default. Explicit sizes are
    scalar and bounded by the available rectangle. All strokes scale together.
    """
    if symbol not in CONTROL_GLYPHS:
        raise ValueError("Unknown control glyph: " + str(symbol))
    available = min(hi[0] - lo[0], hi[1] - lo[1])
    if available <= 0:
        return
    side = min(available, available * .6 if icon_size is None else max(0.0, float(icon_size)))
    if side <= 0:
        return
    unit = side / 24.0
    ox, oy = (lo[0] + hi[0] - side) * .5, (lo[1] + hi[1] - side) * .5
    tint = color if isinstance(color, int) else imgui.get_color_u32(color)
    accent = tint if accent_color is None else (
        accent_color if isinstance(accent_color, int) else imgui.get_color_u32(accent_color)
    )
    stroke = 1.75 * unit if thickness is None else float(thickness)

    def point(x: float, y: float) -> tuple[float, float]:
        return ox + x * unit, oy + y * unit

    def line(*coords: tuple[float, float], closed: bool = False) -> None:
        dl.add_polyline(tuple(point(x, y) for x, y in coords), tint,
                        imgui.DrawFlags.CLOSED if closed else imgui.DrawFlags.NONE, thickness=stroke)

    def rect(x0: float, y0: float, x1: float, y1: float, rounding: float = 1.5) -> None:
        dl.add_rect(point(x0, y0), point(x1, y1), tint, rounding * unit,
                    imgui.DrawFlags.NONE, thickness=stroke)

    if symbol in {"scene", "panels"}:
        rect(2, 3, 22, 21, 2)
        if symbol == "panels":
            line((8, 3), (8, 21))
            line((17, 3), (17, 21))
        else:
            line((5, 17), (10, 11), (14, 15), (18, 9))
    elif symbol == "display":
        for y, slider in ((5, 8), (12, 16), (19, 10)):
            line((3, y), (slider - 2, y))
            line((slider + 2, y), (21, y))
            rect(slider - 2, y - 2, slider + 2, y + 2, 1)
    elif symbol in {"commentary", "commentary_paused"}:
        line((5, 3), (19, 3), (22, 6), (22, 15), (19, 18), (11, 18),
             (5, 22), (5, 18), (2, 15), (2, 6), closed=True)
        if symbol == "commentary_paused":
            line((10, 7), (10, 14))
            line((14, 7), (14, 14))
        else:
            line((7, 8), (17, 8))
            line((7, 13), (14, 13))
    elif symbol == "tasks":
        for y in (5, 12, 19):
            rect(2, y - 1.5, 5, y + 1.5, .6)
            line((9, y), (22, y))
    elif symbol == "components":
        for x in (2, 14):
            for y in (2, 14):
                rect(x, y, x + 8, y + 8)
    elif symbol == "runtime":
        # Match the selected runtime mark: white shell brackets with a warm
        # accent prompt/command stroke in the center.
        line((9, 4), (3, 12), (9, 20))
        line((15, 4), (21, 12), (15, 20))
        dl.add_polyline(tuple(point(x, y) for x, y in ((10, 8), (16, 12), (10, 16))),
                        accent, imgui.DrawFlags.NONE, thickness=stroke)
        dl.add_polyline(tuple(point(x, y) for x, y in ((11, 18), (17, 18))),
                        accent, imgui.DrawFlags.NONE, thickness=stroke)
    elif symbol == "exit":
        line((12, 3), (3, 3), (3, 21), (12, 21))
        line((9, 12), (22, 12))
        line((17, 7), (22, 12), (17, 17))
    elif symbol == "focus":
        for xs, ys in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            line((12 + xs * 5, 12 + ys * 10), (12 + xs * 10, 12 + ys * 10),
                 (12 + xs * 10, 12 + ys * 5))
        line((8, 12), (16, 12))
        line((12, 8), (12, 16))
    elif symbol == "drag":
        for x in (7, 17):
            for y in (3, 12, 21):
                dl.add_circle_filled(point(x, y), 1.6 * unit, tint)
    elif symbol == "actions":
        line((10, 2), (12.5, 8.5), (19, 11), (12.5, 13.5), (10, 20),
             (7.5, 13.5), (1, 11), (7.5, 8.5), closed=True)
        line((20, 16), (20, 22))
        line((17, 19), (23, 19))
    elif symbol == "portal":
        line((2, 5), (8, 2), (16, 5), (22, 2), (22, 19), (16, 22),
             (8, 19), (2, 22), closed=True)
        line((8, 2), (8, 19))
        line((16, 5), (16, 22))
    elif symbol == "plus":
        line((5, 12), (19, 12))
        line((12, 5), (12, 19))
    elif symbol == "more":
        for x in (4, 12, 20):
            dl.add_circle_filled(point(x, 12), 1.7 * unit, tint)
    elif symbol == "pulse":
        line((2, 12), (6, 12), (9, 5), (14, 19), (17, 12), (22, 12))
    elif symbol == "compress":
        for x, dx in ((4, 5), (20, -5)):
            line((x, 3), (x, 8), (x + dx, 8))
            line((x, 8), (x + dx, 3))
            line((x, 21), (x, 16), (x + dx, 16))
            line((x, 16), (x + dx, 21))
    elif symbol == "chart":
        line((3, 3), (3, 21), (22, 21))
        line((7, 15), (12, 9), (16, 12), (22, 4))
        line((17, 4), (22, 4), (22, 9))
    elif symbol == "tick":
        line((4, 12), (9, 17), (20, 6))
    elif symbol == "edit":
        line((14, 4), (18, 8), (8, 18), (3, 21), (5, 16), (18, 3), (21, 6), (18, 9))
        line((13, 21), (22, 21))
    elif symbol == "send":
        line((3, 3), (22, 12), (3, 21), (6, 12), closed=True)
        line((6, 12), (15, 12))
    elif symbol == "archive":
        rect(3, 3, 21, 8, 1)
        line((5, 8), (5, 21), (19, 21), (19, 8))
        line((12, 10), (12, 16))
        line((9, 13), (12, 16), (15, 13))
    elif symbol == "mail-open":
        line((2, 9), (12, 2), (22, 9), (22, 22), (2, 22), closed=True)
        line((2, 9), (9, 15))
        line((22, 9), (15, 15))
        line((2, 22), (10, 14), (14, 14), (22, 22))
    elif symbol == "refresh":
        dl.path_arc_to(point(12, 12), 8 * unit, .4, 5.5, 28)
        dl.path_stroke(tint, imgui.DrawFlags.NONE, stroke)
        line((13, 5), (19, 6), (20, 1))
    elif symbol == "lightbulb":
        dl.path_arc_to(point(12, 8), 6 * unit, 2.4, 7.05, 24)
        dl.path_stroke(tint, imgui.DrawFlags.NONE, stroke)
        line((7.5, 12), (9, 16), (15, 16), (16.5, 12))
        line((9, 19), (15, 19))
        line((10, 22), (14, 22))
    elif symbol == "bug":
        rect(6, 7, 18, 21, 5)
        line((9, 7), (9, 4), (15, 4), (15, 7))
        line((9, 4), (7, 2))
        line((15, 4), (17, 2))
        line((12, 10), (12, 20))
        for y in (10, 15, 20):
            line((2, y), (6, y))
            line((18, y), (22, y))
    elif symbol in {"check", "clock", "timer", "loader"}:
        if symbol == "loader":
            dl.path_arc_to(point(12, 12), 9 * unit, .5, 5.3, 24)
            dl.path_stroke(tint, imgui.DrawFlags.NONE, stroke)
        else:
            dl.add_circle(point(12, 13 if symbol == "timer" else 12), 9 * unit, tint, thickness=stroke)
        if symbol == "check":
            line((7, 12), (10, 15), (17, 8))
        elif symbol in {"clock", "timer"}:
            line((12, 7), (12, 13), (16, 15))
            if symbol == "timer":
                line((9, 1), (15, 1))
    elif symbol == "gem":
        line((3, 9), (7, 3), (17, 3), (21, 9), (12, 21), closed=True)
        line((3, 9), (21, 9))
        line((7, 3), (9, 9), (12, 21), (15, 9), (17, 3))
    elif symbol == "pause":
        rect(6, 4, 9, 20, 0)
        rect(15, 4, 18, 20, 0)
    elif symbol == "play":
        line((6, 3), (21, 12), (6, 21), closed=True)
    elif symbol == "step_back":
        line((6, 4), (6, 20))
        line((19, 4), (9, 12), (19, 20), closed=True)
    elif symbol == "step_forward":
        line((18, 4), (18, 20))
        line((5, 4), (15, 12), (5, 20), closed=True)
    elif symbol == "warning":
        line((12, 3), (23, 21), (1, 21), closed=True)
        line((12, 8), (12, 14))
        dl.add_circle_filled(point(12, 18), unit, tint)
    elif symbol == "image":
        rect(2, 2, 22, 22, 3)
        dl.add_circle(point(8, 8), 2 * unit, tint, thickness=stroke)
        line((3, 20), (10, 13), (14, 17), (18, 10), (22, 14))
    elif symbol == "sparkles":
        line((12, 2), (15, 9), (22, 12), (15, 15), (12, 22), (9, 15), (2, 12), (9, 9), closed=True)
    elif symbol == "box":
        line((12, 2), (22, 7), (22, 17), (12, 22), (2, 17), (2, 7), closed=True)
        line((2, 7), (12, 12), (22, 7))
        line((12, 12), (12, 22))
    elif symbol == "workflow":
        rect(2, 2, 9, 9)
        rect(15, 15, 22, 22)
        line((9, 5), (18, 5), (18, 15))
    elif symbol == "chevron_down":
        line((6, 9), (12, 15), (18, 9))
    elif symbol == "chevron_up":
        line((6, 15), (12, 9), (18, 15))
    elif symbol in {"arrow_up", "arrow_down", "sort"}:
        if symbol in {"arrow_up", "sort"}:
            x = 8 if symbol == "sort" else 12
            line((x, 20), (x, 4))
            line((x-4, 8), (x, 4), (x+4, 8))
        if symbol in {"arrow_down", "sort"}:
            x = 17 if symbol == "sort" else 12
            line((x, 4), (x, 20))
            line((x-4, 16), (x, 20), (x+4, 16))
    elif symbol == "close":
        line((6, 6), (18, 18))
        line((18, 6), (6, 18))
    elif symbol == "inbox":
        line((5, 4), (19, 4), (22, 13), (22, 21), (2, 21), (2, 13), closed=True)
        line((2, 13), (8, 13), (10, 16), (14, 16), (16, 13), (22, 13))
