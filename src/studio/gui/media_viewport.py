"""Shared image viewport geometry and native ImGui input ownership."""
from __future__ import annotations

from dataclasses import dataclass
import math

from slimgui import imgui

from .widgets import CustomWidgets


@dataclass
class MediaViewportState:
    zoom: float = 1.0
    pan: tuple[float, float] = (0.0, 0.0)

    def fit(self) -> None:
        self.zoom, self.pan = 1.0, (0.0, 0.0)

    def zoom_at(self, factor: float, pointer: tuple[float, float], size: tuple[float, float]) -> None:
        zoom = min(256.0, max(.1, self.zoom * factor))
        relative = (pointer[0] - size[0] / 2, pointer[1] - size[1] / 2)
        factor = zoom / self.zoom
        self.pan = tuple(relative[i] - (relative[i] - self.pan[i]) * factor for i in range(2))
        self.zoom = zoom

    def actual_size(self, size: tuple[float, float], image_size: tuple[float, float], *,
                    pixel_scale: float = 1.0) -> None:
        fit_scale = min(size[0] / max(1, image_size[0]), size[1] / max(1, image_size[1]))
        self.zoom, self.pan = 1.0 / max(1e-8, fit_scale * pixel_scale), (0.0, 0.0)

    def image_rect(self, size: tuple[float, float], image_size: tuple[float, float]) -> tuple[float, float, float, float]:
        iw, ih = image_size
        scale = min(size[0] / max(1, iw), size[1] / max(1, ih)) * self.zoom
        w, h = iw * scale, ih * scale
        return (size[0] / 2 + self.pan[0] - w / 2, size[1] / 2 + self.pan[1] - h / 2, w, h)


def draw_media_viewport(ident: str, tex_id: int, image_size: tuple[float, float],
                        size: tuple[float, float], state: MediaViewportState, *, checker: bool = False) -> bool:
    """Wheel zooms at cursor; left/middle drag pans; double click fits."""
    lo = imgui.get_cursor_screen_pos()
    CustomWidgets.invisible_button(ident, size, play_sound=False,
        flags=imgui.ButtonFlags.MOUSE_BUTTON_LEFT | imgui.ButtonFlags.MOUSE_BUTTON_MIDDLE)
    hovered = imgui.is_item_hovered()
    io = imgui.get_io()
    changed = False
    if hovered and io.mouse_wheel:
        state.zoom_at(math.pow(1.18, io.mouse_wheel), (io.mouse_pos[0] - lo[0], io.mouse_pos[1] - lo[1]), size)
        changed = True
    if imgui.is_item_active() and (imgui.is_mouse_dragging(imgui.MouseButton.LEFT) or imgui.is_mouse_dragging(imgui.MouseButton.MIDDLE)):
        state.pan = (state.pan[0] + io.mouse_delta[0], state.pan[1] + io.mouse_delta[1])
        changed = True
    if hovered and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
        state.fit()
        changed = True
    x, y, w, h = state.image_rect(size, image_size)
    draw = imgui.get_window_draw_list()
    draw.push_clip_rect(lo, (lo[0] + size[0], lo[1] + size[1]), True)
    try:
        if checker:
            tile = 16.0
            for row in range(math.ceil(size[1] / tile)):
                for column in range(math.ceil(size[0] / tile)):
                    shade = .17 if (row + column) % 2 else .23
                    a = (lo[0] + column * tile, lo[1] + row * tile)
                    draw.add_rect_filled(a, (min(a[0] + tile, lo[0] + size[0]), min(a[1] + tile, lo[1] + size[1])),
                                         imgui.get_color_u32((shade, shade, shade, 1)))
        draw.add_image(tex_id, (lo[0] + x, lo[1] + y), (lo[0] + x + w, lo[1] + y + h))
    finally:
        draw.pop_clip_rect()
    return changed
