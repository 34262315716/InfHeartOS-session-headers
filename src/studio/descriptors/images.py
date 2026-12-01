from __future__ import annotations

from typing import Callable, Iterator, TYPE_CHECKING

from slimgui import imgui

from ..context_menu.manager import ContextMenuManager
from ..context_menu.providers.image_tool import ImageToolMenuProvider
from ..core.asset_list import MediaType
from ..core.image_asset import ImageAsset, ImageAssetList, ImageSource, build_image_ref
from ..descriptors.asset_list import (
    AssetListDescriptorBase,
    asset_cell_rounding,
    hover_preview_allowed,
    prompt_shortcut_modifier,
    reference_cell_label,
    reference_display_label,
)
from ..descriptors.base import PropertyType
from ..descriptors.factory import DescriptorFactory
from ..descriptors.image_media_tools import register_image_media_tools
from ..descriptors.media_tool_ui import draw_media_tool_toolbar
from ..descriptors.render_source_config import (
    RenderSourceConfigPopup,
    draw_render_source_tooltip as draw_virtual_source_tooltip,
)
from ..descriptors.reference_cell import (
    draw_reference_close_icon,
    reference_close_button,
    render_reference_add_cell,
    render_reference_image_cell,
)
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.themes import get_theme
from ..gui.asset_drag import asset_drag_source, current_asset_payload
from ..gui.components.loading_spinner import draw_loading_spinner
from ..gui.controls import ImageCell, ImageCellResult
from ..gui.reference_drop_targets import reference_payload
from ..gui.paint import draw_ellipsized_text
from ..gui.texture import TexturePool
from ..gui.tooltip import (
    HoverPriority,
    HoverRect,
    clear_hover_delay,
    draw_text_tooltip,
    place_hover_overlay,
    prepare_hover_window,
    request_custom_hover,
    tooltip_window,
)
from ..gui.window_bounds import ViewportSafeRect, get_viewport_safe_rect
from ..gui.widgets import mouse_hovering_rect

if TYPE_CHECKING:
    from ..studio import AIStudio, StudioWrapper

from ..image_edit.matting_activity import matting_submitting
from ...i18n import _T
from ...utils import get_pref

# Preview tooltips keep their own compact rhythm. Theme item_spacing is 12-18px
# and turns a wrapped shortcut caption into a padded island above the image.
_PREVIEW_WINDOW_PADDING = 12.0
_PREVIEW_ITEM_SPACING = (8.0, 4.0)


def _image_preview_layout(
    mouse_pos: tuple[float, float],
    texture_size: tuple[float, float],
    safe: ViewportSafeRect,
    *,
    anchor: HoverRect | None = None,
    preferred: str = "BELOW",
    anchor_bottom: float | None = None,
    scale: float = 1.0,
    gap: float = 16.0,
    window_padding: float = 12.0,
    text_height: float = 72.0,
    min_window_width: float = 260.0,
    allow_upscale: bool = True,
    upscale_max_edge: float = 96.0,
    upscale_target_edge: float = 240.0,
    large_preview: bool = False,
    follow_pointer: bool = True,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Fit and place a hover preview without covering its trigger.

    Vertical placements keep their anchor-derived Y (below the trigger,
    flipping above when space is short) so the window does not jitter, while
    X re-centers on the pointer every frame, clamped inside the safe rect.
    """
    tex_w = max(1.0, texture_size[0] * scale)
    tex_h = max(1.0, texture_size[1] * scale)
    if anchor is None:
        if anchor_bottom is None:
            anchor = HoverRect(mouse_pos, mouse_pos)
            preferred = "LEFT"
        else:
            anchor = HoverRect(
                (mouse_pos[0], anchor_bottom),
                (mouse_pos[0], anchor_bottom),
            )

    side = preferred.upper()
    vertical_space = {
        "BELOW": max(0.0, safe.y_max - anchor.max[1] - gap),
        "ABOVE": max(0.0, anchor.min[1] - safe.y_min - gap),
    }
    horizontal_space = {
        "RIGHT": max(0.0, safe.x_max - anchor.max[0] - gap),
        "LEFT": max(0.0, anchor.min[0] - safe.x_min - gap),
    }

    def fitted_image_size(candidate: str) -> tuple[float, float, float]:
        if candidate in vertical_space:
            max_window_w = safe.width
            max_window_h = vertical_space[candidate]
        else:
            max_window_w = horizontal_space[candidate]
            max_window_h = safe.height
        max_image_w = max(
            1.0,
            min(safe.width * (0.94 if large_preview else 0.7), max_window_w) - window_padding * 2.0,
        )
        max_image_h = max(
            1.0,
            min(safe.height * (0.94 if large_preview else 0.7), max_window_h)
            - window_padding * 2.0
            - text_height,
        )
        fit_limit = 1.0
        natural_long_edge = max(tex_w, tex_h)
        if allow_upscale and natural_long_edge <= max(1.0, upscale_max_edge):
            fit_limit = max(
                1.0,
                max(1.0, upscale_target_edge) / natural_long_edge,
            )
        fit = min(fit_limit, max_image_w / tex_w, max_image_h / tex_h)
        return tex_w * fit, tex_h * fit, fit

    if large_preview:
        # Bench previews use the largest available side while keeping their
        # trigger uncovered, rather than squeezing under a thumbnail row.
        side = max(("LEFT", "RIGHT", "BELOW", "ABOVE"), key=lambda candidate: fitted_image_size(candidate)[2])
    elif side in vertical_space:
        opposite = "ABOVE" if side == "BELOW" else "BELOW"
        if fitted_image_size(opposite)[2] > fitted_image_size(side)[2]:
            side = opposite
    else:
        side = side if side in horizontal_space else "LEFT"
        opposite = "RIGHT" if side == "LEFT" else "LEFT"
        if fitted_image_size(opposite)[2] > fitted_image_size(side)[2]:
            side = opposite

    image_w, image_h, _fit = fitted_image_size(side)
    image_size = (image_w, image_h)

    window_w, window_h = _image_preview_window_size(
        image_size,
        safe,
        window_padding=window_padding,
        text_height=text_height,
        min_window_width=min_window_width,
    )
    window_pos, placed_side = place_hover_overlay(
        anchor,
        (window_w, window_h),
        safe,
        preferred=side,
        gap=gap,
    )
    if follow_pointer and placed_side in ("BELOW", "ABOVE"):
        # X follows the pointer; Y stays owned by the stable anchor rect.
        max_x = max(safe.x_min, safe.x_max - window_w)
        follow_x = min(max(mouse_pos[0] - window_w * 0.5, safe.x_min), max_x)
        window_pos = (follow_x, window_pos[1])
    return window_pos, image_size


def _image_preview_text_height(
    line_count: int,
    line_height: float,
    line_step: float,
    content_gap: float,
) -> float:
    count = max(0, int(line_count))
    if count == 0:
        return 0.0
    return (
        max(1.0, float(line_height))
        + (count - 1) * max(1.0, float(line_step))
        + max(0.0, float(content_gap))
    )


def _image_preview_window_size(
    image_size: tuple[float, float],
    safe: ViewportSafeRect,
    *,
    window_padding: float = 12.0,
    text_height: float = 72.0,
    min_window_width: float = 260.0,
) -> tuple[float, float]:
    padding = max(0.0, float(window_padding))
    window_w = max(
        float(min_window_width),
        max(1.0, float(image_size[0])) + padding * 2.0,
    )
    window_h = (
        max(1.0, float(image_size[1]))
        + padding * 2.0
        + max(0.0, float(text_height))
    )
    return min(safe.width, window_w), min(safe.height, window_h)


def _draw_image_preview_text_line(
    text: str,
    width: float,
    color: tuple[float, float, float, float],
) -> None:
    line_w = max(1.0, float(width))
    line_h = max(1.0, float(imgui.get_text_line_height()))
    pmin = imgui.get_cursor_screen_pos()
    pmax = (pmin[0] + line_w, pmin[1] + line_h)
    imgui.dummy((line_w, line_h))
    draw_ellipsized_text(
        imgui.get_window_draw_list(),
        pmin,
        pmax,
        " ".join(str(text).split()),
        color,
    )


class AppHelperDraw:
    def draw_tips_with_title(
        self: "AIStudio",
        tips: list[str],
        title: str,
        **positioning,
    ):
        localized_title = _T(title) if title else ""
        localized_tips = (_T(tip) for tip in tips if tip)
        draw_text_tooltip(self, localized_title, localized_tips, **positioning)

    @staticmethod
    def draw_image_preview_tooltip(
        app: "AIStudio",
        icon: int,
        title_line: str,
        *,
        note: str = "",
        details: str = "",
        shortcut_hint: str = "",
        button_id: str = "##AssetImagePreview",
        anchor: HoverRect | None = None,
        preferred: str = "BELOW",
        anchor_bottom: float | None = None,
        hover_key: str | None = None,
        hover_delay_ms: float = 0.0,
        preview_size: tuple[float, float] | None = None,
        large_preview: bool = False,
        min_window_width: float = 260.0,
        on_selected: Callable[[], None] | None = None,
        image_overlay: Callable[[tuple[float, float], tuple[float, float]], None] | None = None,
        reveal: float = 1.0,
        follow_pointer: bool = True,
        _deferred: bool = True,
    ) -> bool:
        if _deferred:
            return request_custom_hover(
                lambda: AppHelperDraw.draw_image_preview_tooltip(
                    app,
                    icon,
                    title_line,
                    note=note,
                    details=details,
                    shortcut_hint=shortcut_hint,
                    button_id=button_id,
                    anchor=anchor,
                    preferred=preferred,
                    anchor_bottom=anchor_bottom,
                    hover_key=hover_key,
                    hover_delay_ms=hover_delay_ms,
                    preview_size=preview_size,
                    large_preview=large_preview,
                    min_window_width=min_window_width,
                    on_selected=on_selected,
                    image_overlay=image_overlay,
                    reveal=reveal,
                    follow_pointer=follow_pointer,
                    _deferred=False,
                ),
                priority=HoverPriority.CONTENT_PREVIEW,
                reject=(
                    (lambda: clear_hover_delay(app, hover_key))
                    if hover_key is not None
                    else None
                ),
                select=on_selected,
            )
        if hover_key is not None and not prepare_hover_window(
            app,
            anchor=None,
            overlay_size=(1.0, 1.0),
            safe_rect=None,
            hover_key=hover_key,
            hover_delay_ms=hover_delay_ms,
        ):
            return False
        tex = TexturePool.get_tex(icon)
        safe = get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=False,
        )
        theme = get_theme()
        text_lines = tuple(
            (text, color)
            for text, color in (
                (title_line, theme.palette.text),
                (note, theme.palette.text),
                (details, theme.palette.text_muted),
            )
            if text
        )
        content_gap = _PREVIEW_ITEM_SPACING[1]
        line_height = max(1.0, float(imgui.get_text_line_height()))
        line_step = line_height + content_gap
        # Some headless/host integrations expose only the draw-list subset of
        # ImGui.  Use the native measurement when available and a conservative
        # estimate otherwise; this path only decides how much title width the
        # inline shortcut occupies and never changes the actual preview geometry.
        measure_text = getattr(imgui, "calc_text_size", None)
        if callable(measure_text):
            text_width = lambda value: float(measure_text(value)[0])
        else:
            text_width = lambda value: len(str(value)) * line_height * 0.5
        natural_size = preview_size or (tex.width, tex.height)
        shortcut_width = text_width(shortcut_hint) if shortcut_hint else 0.0

        def resolve_layout(lines):
            resolved_text_height = _image_preview_text_height(
                len(lines),
                line_height,
                line_step,
                content_gap,
            )
            resolved_pos, resolved_image_size = _image_preview_layout(
                imgui.get_mouse_pos(),
                natural_size,
                safe,
                anchor=anchor,
                preferred=preferred,
                anchor_bottom=anchor_bottom,
                scale=1.0 if preview_size is not None else app.screen_scale,
                text_height=resolved_text_height,
                min_window_width=min_window_width,
                allow_upscale=preview_size is None,
                large_preview=large_preview,
                follow_pointer=follow_pointer,
            )
            resolved_window_size = _image_preview_window_size(
                resolved_image_size,
                safe,
                text_height=resolved_text_height,
                min_window_width=min_window_width,
            )
            return (
                resolved_pos,
                resolved_image_size,
                resolved_window_size,
                resolved_text_height,
            )

        window_pos, image_size, window_size, text_height = resolve_layout(text_lines)
        content_width = max(1.0, window_size[0] - _PREVIEW_WINDOW_PADDING * 2.0)
        # Keep the shortcut on the title row. Wrapping it onto its own line
        # inherits the host theme's item spacing and reads as empty padding
        # above and below "MMB: Details".
        shortcut_inline = bool(shortcut_hint and title_line)
        if shortcut_hint and not shortcut_inline:
            text_lines = (*text_lines, (shortcut_hint, theme.palette.text_muted))
            window_pos, image_size, window_size, text_height = resolve_layout(text_lines)
            content_width = max(1.0, window_size[0] - _PREVIEW_WINDOW_PADDING * 2.0)
        if safe.width < 25.0 or safe.height < 25.0 + text_height:
            return False
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.card)
        imgui.push_style_var(
            imgui.StyleVar.WINDOW_PADDING,
            (_PREVIEW_WINDOW_PADDING, _PREVIEW_WINDOW_PADDING),
        )
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, _PREVIEW_ITEM_SPACING)
        reveal = min(1.0, max(0.0, reveal))
        if reveal < 1:
            # Keep final layout dimensions from frame one. Scaling the window
            # but not text/padding briefly overflows the native tooltip.
            window_pos = (window_pos[0], min(safe.y_max - window_size[1], window_pos[1] + 8 * (1 - reveal)))
        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * reveal)
        imgui.set_next_window_pos(window_pos, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(window_size, imgui.Cond.ALWAYS)
        with tooltip_window():
            for index, (text, color) in enumerate(text_lines):
                if index == 0 and shortcut_inline:
                    line_start_x = imgui.get_cursor_pos_x()
                    title_line_width = max(
                        1.0,
                        content_width - shortcut_width - _PREVIEW_ITEM_SPACING[0],
                    )
                    _draw_image_preview_text_line(text, title_line_width, color)
                    imgui.same_line()
                    imgui.set_cursor_pos_x(
                        line_start_x
                        + max(0.0, content_width - shortcut_width)
                    )
                    _draw_image_preview_text_line(shortcut_hint, shortcut_width, theme.palette.text_muted)
                    continue
                _draw_image_preview_text_line(text, content_width, color)
            canvas_tex_width, canvas_tex_height = image_size
            get_cursor_x = getattr(imgui, "get_cursor_pos_x", None)
            set_cursor_x = getattr(imgui, "set_cursor_pos_x", None)
            if (
                canvas_tex_width < content_width
                and callable(get_cursor_x)
                and callable(set_cursor_x)
            ):
                set_cursor_x(get_cursor_x() + (content_width - canvas_tex_width) * 0.5)
            imgui.invisible_button(button_id, (canvas_tex_width, canvas_tex_height))
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            imgui.get_window_draw_list().add_image_rounded(
                icon, pmin, pmax, (0, 0), (1, 1), imgui.get_color_u32((1, 1, 1, 1)), theme.radius.card * 0.8
            )
            if image_overlay is not None:
                image_overlay(pmin, pmax)
        imgui.pop_style_var(4)
        return True

    @staticmethod
    def draw_media_icon_tooltip(
        app: "AIStudio",
        title_line: str,
        icon: int,
        *,
        note: str = "",
        details: str = "",
        shortcut_hint: str = "",
        icon_size: float = 72.0,
        anchor: HoverRect | None = None,
        preferred: str = "BELOW",
        hover_key: str | None = None,
        hover_delay_ms: float = 0.0,
        on_selected: Callable[[], None] | None = None,
    ) -> bool:
        return AppHelperDraw.draw_image_preview_tooltip(
            app,
            icon,
            title_line,
            note=note,
            details=details,
            shortcut_hint=shortcut_hint,
            button_id=f"##MediaIconPreview_{icon}",
            anchor=anchor,
            preferred=preferred,
            hover_key=hover_key,
            hover_delay_ms=hover_delay_ms,
            preview_size=(icon_size, icon_size),
            min_window_width=260.0,
            on_selected=on_selected,
        )


@DescriptorFactory.register
class StudioImagesDescriptor(AssetListDescriptorBase):
    ptype: PropertyType = PropertyType.IMAGE_LIST
    accepted_media_types = (MediaType.IMAGE,)

    def __init__(self, *args, **kwargs):
        self.value: ImageAssetList
        super().__init__(*args, **kwargs)
        # 使用新的 ContextMenuManager 替代旧的状态变量
        self._ctx_menu = ContextMenuManager(popup_id=f"##RefImageCtxMenu_{self.widget_name}", provider=ImageToolMenuProvider())
        self._render_source_config = RenderSourceConfigPopup(self.widget_name, _T)
        self._image_cell = ImageCell(f"##{self.widget_name}_cell")
        self.add_custom_display_end(self._display_image_tools)

    def _calc_window_title(self) -> str:
        return "##Image"

    def _texture_source_paths(self) -> Iterator[str]:
        for asset in self.value:
            if asset is not None and asset.path:
                yield asset.path

    def display_empty_asset_cell(self, app: "AIStudio", size: float):
        self.display_upload_image(app, size)

    def display_asset_cell(self, app: "AIStudio", asset: ImageAsset, size: float, index: int):
        self.display_image_with_close(app, asset, size, index)

    def after_asset_grid(self, wrapper: "StudioWrapper", app: "AIStudio"):
        self._draw_image_context_menu(wrapper, app)
        self._render_source_config.draw(app)

    def _display_image_tools(self, _, wrapper: "StudioWrapper", app: "AIStudio"):
        draw_media_tool_toolbar(self, wrapper, app, id_prefix="Image", tooltip_drawer=AppHelperDraw.draw_tips_with_title)

    def display_upload_image(self, app: "AIStudio", size: float, *, label: str | None = None,
                             icon_name: str = "media/source_add") -> ImageCellResult:
        imgui.begin_group()
        theme = self._frame_theme if self._frame_theme is not None else get_theme()
        pref = get_pref()
        bar_label = reference_cell_label(
            _T("Add"),
            size,
            show_names=pref.show_reference_asset_names,
            shortcut_active=False,
        )
        if label is not None:
            bar_label = label
        result = render_reference_add_cell(app, self._image_cell, size, bar_label, theme, icon_name=icon_name)
        if result.clicked:
            pos = imgui.get_mouse_pos()
            imgui.set_next_window_pos((pos[0] - 40, pos[1] + 50), cond=imgui.Cond.ALWAYS)
            self.adapter.on_image_action(self.widget_name, "upload_image")
        imgui.end_group()
        return result

    def display_image_with_close(self, app: "AIStudio", asset: ImageAsset, size: float, index: int = -1,
                                 *, label: str | None = None) -> ImageCellResult | None:
        if asset is None:
            return
        is_render_source = asset.source_type.is_render_source
        if not asset.path and not is_render_source:
            return
        if is_render_source and not asset.path:
            if asset.source_type == ImageSource.FRAME:
                icon = TexturePool.get_tex_id("media/source_frame")
            else:
                icon = TexturePool.get_tex_id("media/source_camera")
        else:
            icon = TexturePool.get_tex_id(asset.path)
        tex = TexturePool.get_tex(icon)
        binding = None
        if is_render_source:
            bar_label = reference_display_label(
                None,
                build_image_ref(asset.seq),
                asset=asset,
                translate=_T,
            )
        else:
            binding = self._reference_binding(asset)
            bar_label = reference_display_label(
                binding,
                build_image_ref(asset.seq),
            )
        shortcut_modifier = prompt_shortcut_modifier(self._prompt_input_active)
        shortcut_label_active = False
        if (
            0 <= index < 9
            and shortcut_modifier == "ctrl"
        ):
            bar_label = f"Ctrl+{index + 1}"
            shortcut_label_active = True
        elif (
            not is_render_source
            and shortcut_modifier == "alt"
            and binding is not None
        ):
            shortcut_slot = self._library_shortcut_slots.get(
                (binding.source_kind, binding.source_id)
            )
            if shortcut_slot is not None:
                bar_label = f"Alt+{shortcut_slot + 1}"
                shortcut_label_active = True
        imgui.begin_group()
        theme = self._frame_theme if self._frame_theme is not None else get_theme()
        pref = get_pref()
        display_label = reference_cell_label(
            bar_label,
            size,
            show_names=pref.show_reference_asset_names,
            shortcut_active=shortcut_label_active,
        )
        if label is not None:
            display_label = label
        result = render_reference_image_cell(
            app, self._image_cell, icon, size, display_label, theme,
            fit_mode=pref.reference_thumbnail_display_mode, virtual=is_render_source,
        )
        asset_drag_source(
            app, reference_payload(self, asset, index), icon, (size, size),
            group=f"reference:{id(self.value)}",
            candidates=lambda: [reference_payload(self, value, position) for position, value in enumerate(self.value)],
        )
        pmin, pmax = result.pmin, result.pmax
        if matting_submitting("reference", asset.id):
            draw_loading_spinner(imgui.get_window_draw_list(), pmin, pmax, unit=GLOBAL_SCALE,
                                 scrim=True, rounding=asset_cell_rounding(size, theme), theme=theme)
        is_active = result.active
        cell_mouse_hover = mouse_hovering_rect(pmin, pmax)
        is_hovered = (not is_active) and cell_mouse_hover
        if result.clicked and not (app.io.key_ctrl or app.io.key_shift) and current_asset_payload(app) is None:
            if is_render_source:
                self._render_source_config.request_open(asset, index)
            else:
                pos = imgui.get_mouse_pos()
                imgui.set_next_window_pos((pos[0] - 40, pos[1] + 50), cond=imgui.Cond.ALWAYS)
                self.adapter.on_image_action(self.widget_name, "replace_image", index)
        if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
            self._ctx_menu.request_open((asset, index, self.value))

        drag_dropped = current_asset_payload(app) is not None
        close = reference_close_button(f"##{self.title}_{self.widget_name}x", enabled=not drag_dropped)
        if close.clicked:
            self.adapter.on_image_action(self.widget_name, "delete_image", index)
        isx = imgui.get_style().cell_padding[0]

        close_mouse_hover = close.pmin is not None and mouse_hovering_rect(close.pmin, close.pmax)
        is_image = not self._ctx_menu.is_active() and not asset.source_type.is_render_source
        if not drag_dropped and is_hovered and hover_preview_allowed():
            # 图片的预览
            if is_image:
                file_name = asset.name
                reference_title, reference_note = self._reference_title_note(asset)
                AppHelperDraw.draw_image_preview_tooltip(
                    app,
                    icon,
                    reference_title or file_name,
                    note=reference_note,
                    details=f"{build_image_ref(asset.seq)} · {tex.width}x{tex.height}",
                    button_id=f"##{self.widget_name}_image_preview_{index}",
                    anchor=HoverRect(pmin, pmax),
                    preferred="BELOW",
                    hover_key=f"reference_image:{self.widget_name}:{asset.id}",
                    hover_delay_ms=0.0,
                )
            else:
                if not self._render_source_config.suppresses_hover_for(asset):
                    draw_virtual_source_tooltip(
                        app,
                        asset,
                        _T,
                        anchor=HoverRect(pmin, pmax),
                    )

        if is_hovered or close_mouse_hover:
            # 关闭按钮图标（所有来源都显示：普通图、相机渲染、帧渲染）
            draw_reference_close_icon(close, theme)

        imgui.same_line()
        imgui.dummy((isx, 0))
        imgui.end_group()
        return result

    def _draw_image_context_menu(self, wrapper: "StudioWrapper", app: "AIStudio"):
        app.ui_window = "REFERENCE"  # TODO: 临时方法,需要修改
        self._ctx_menu.draw(app)

register_image_media_tools(_T)
