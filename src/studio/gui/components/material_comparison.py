"""Side-by-side texture review using the two equally framed PBR renders."""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ..texture import TexturePool
from ..app.themes.manager import get_theme
from ..controls import Button, text_button_style
from ..paint import draw_ellipsized_text
from ..scene_surfaces import draw_framed_surface
from ..tooltip import request_item_tooltip
from ....i18n import _T


@dataclass(frozen=True)
class VersionChoice:
    key: str
    title: str
    detail: str = ""
    cover: str = ""


def draw_version_choices(choices: tuple[VersionChoice, ...], active: str | None, unit: float,
                         rects: dict) -> str | None:
    """Expose Original and short version labels directly; a long series stays in one row."""
    if not choices:
        return None
    width = imgui.get_content_region_avail()[0]
    if len(choices) > 4 or width < len(choices) * 54 * unit:
        index = next((i for i, choice in enumerate(choices) if choice.key == active), -1)
        current = choices[index].title if index >= 0 else _T("Choose a version")
        step = min(32 * unit, width / 5)
        gap = imgui.get_style().item_spacing[0]
        selected = None
        imgui.begin_disabled(index <= 0)
        if imgui.button("‹##PreviousMaterialVersion", (step, 0)) and index > 0:
            selected = choices[index - 1].key
        rects["version:previous"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        imgui.end_disabled()
        imgui.same_line()
        imgui.set_next_item_width(max(1, width - 2 * (step + gap)))
        if imgui.begin_combo("##MaterialVersionList", current):
            try:
                for choice in choices:
                    caption = " ".join(choice.detail.split())[:64]
                    clicked, _ = imgui.selectable((choice.title + (" · " + caption if caption else "")) +
                                                   "###version-" + choice.key, choice.key == active)
                    rects["version:" + choice.key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                    if clicked:
                        selected = choice.key
            finally:
                imgui.end_combo()
        imgui.same_line()
        imgui.begin_disabled(index + 1 >= len(choices))
        if imgui.button("›##NextMaterialVersion", (step, 0)) and index + 1 < len(choices):
            selected = choices[index + 1].key
        rects["version:next"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        imgui.end_disabled()
        return selected
    gap = imgui.get_style().item_spacing[0]
    cell = max(1, (width - gap * (len(choices) - 1)) / len(choices))
    theme = get_theme()
    selected = None
    for i, choice in enumerate(choices):
        if i:
            imgui.same_line()
        skin = theme.skins.segment.selected if choice.key == active else theme.skins.segment.default
        clicked = Button(text_button_style(skin.fill, skin.label), "##MaterialVersion" + choice.key).size(
            cell, 32 * unit).align(.72 if choice.cover else .5, .5).render(choice.title)
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        rects["version:" + choice.key] = (lo, hi)
        if choice.cover and cell > 53 * unit:
            texture = TexturePool.get_tex_id_async(choice.cover, max_dimension=256)
            w, h = TexturePool.get_source_size(texture) or (1, 1)
            u = max(0., 1 - h / max(w, 1)) * .5
            v = max(0., 1 - w / max(h, 1)) * .5
            imgui.get_window_draw_list().add_image_rounded(texture, (lo[0] + 3 * unit, lo[1] + 3 * unit),
                (lo[0] + 29 * unit, hi[1] - 3 * unit), (u, v), (1 - u, 1 - v), 0xFFFFFFFF, 3 * unit)
        if choice.detail and imgui.is_item_hovered():
            request_item_tooltip(choice.detail)
        if clicked:
            selected = choice.key
    return selected


def draw_material_reference(path: str, name: str, unit: float, *, expanded: bool = False) -> bool:
    """A fitted thumbnail leaves the full image visible, including portrait and panorama references."""
    width = max(1, imgui.get_content_region_avail()[0])
    height = (172 if path and expanded else 84 if path else 38) * unit
    clicked = imgui.invisible_button("##TextureReference", (width, height))
    lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
    draw = imgui.get_window_draw_list()
    draw_framed_surface(draw, lo, hi, unit=unit, hovered=imgui.is_item_hovered())
    left = lo[0] + 8 * unit
    if path:
        texture = TexturePool.get_tex_id_async(path, max_dimension=512)
        dims = TexturePool.get_source_size(texture)
        box = min(height - 12 * unit, width * .52)
        if dims and min(dims) > 0:
            scale = min(box / dims[0], (height - 12 * unit) / dims[1])
            w, h = dims[0] * scale, dims[1] * scale
            x, y = left + (box - w) / 2, lo[1] + (height - h) / 2
            draw.add_image(texture, (x, y), (x + w, y + h))
        left += box + 10 * unit
    draw_ellipsized_text(draw, (left, lo[1]), (hi[0] - 5 * unit, hi[1]),
                         name if path else _T("Choose or drop a material reference image"),
                         imgui.get_style_color_vec4(imgui.Col.TEXT))
    return clicked


@dataclass(frozen=True)
class MaterialComparison:
    original: str
    candidate: str


def draw_material_comparison(spec: MaterialComparison, unit: float) -> None:
    width = max(1., imgui.get_content_region_avail()[0])
    together = width >= 220 * unit
    width = min(260 * unit, (width - imgui.get_style().item_spacing[0]) / 2 if together else width)
    for index, (title, preview) in enumerate((("Original material", spec.original), ("Candidate material", spec.candidate))):
        if index and together:
            imgui.same_line()
        imgui.begin_group()
        try:
            imgui.text_wrapped(_T(title))
            imgui.image(TexturePool.get_tex_id(preview), (width, width))
        finally:
            imgui.end_group()
