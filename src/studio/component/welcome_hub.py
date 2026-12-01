"""A compact start page that shares Studio chrome and existing task owners."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .start_page_actions import StartPageActions
from .start_page_preferences import set_start_page_on_startup
from ..account import Account
from ..gui.app.style_scopes import push_shell_window
from ..gui.app.animation import Easing, Tween
from ..gui import effects_policy
from ..gui.app.themes import Theme, get_theme
from ..gui.app.themes.const import _rgb
from ..gui.app.themes.presentation import workspace_navigation_fill
from ..gui.display_scale import ui_unit
from ..gui.material_symbols import material_icon
from ..gui.panel_header import PanelHeaderState
from ..gui.header_close import draw_header_close_button
from ..gui.panel_resize import draw_window_drag_handle
from ..gui.paint import (
    draw_ellipsized_text,
    draw_smooth_rect,
    draw_smooth_rect_filled,
)
from ..gui.scene_surfaces import action_tile, draw_framed_surface, scene_button
from ..gui.texture import TexturePool
from ..gui.tooltip import BLENDER_TOOLTIP_DELAY_MS, hover_delay_elapsed, request_item_tooltip
from ..gui.video_preview import VideoPlaybackPreview
from ..gui.widgets import CustomWidgets, mouse_hovering_rect
from ..gui.window_bounds import ViewportSafeRect, center_pos_in_safe, clamp_pos, get_viewport_safe_rect
from ...i18n import _T
from ...logger import logger
from ...utils import get_pref

if TYPE_CHECKING:
    from ..panels.app import AIStudio

PROCESS_CLAIM_KEY = "_blender_ai_studio_welcome_hub_shown"
_ARTWORK_ICON = "illustrations/welcome/opening"
_IDENTITY_ICON = "brand/tripo-mark"
_WELCOME_VIDEO_PATH = str(Path(__file__).resolve().parents[3] / "assets" / "videos" / "welcome" / "opening.webm")
_WELCOME_ENTER_DURATION = .24
_WELCOME_ENTER_OFFSET = (0.0, 16.0)
# Caption glyph centre below the text line top, in em of the requested font
# size. ImGui scales glyphs by size / (ascender - descender), so the heavy face
# (hhea 1160 / -288, OS/2 cap height 733) puts its ascent at 0.80 of the size and
# its cap centre at 0.80 - 0.51 / 2 = 0.55, which is where the mixed
# `Tripo·无限之心OS` line is aligned. Centring the reported line box puts the
# caption visibly low: that box is the full em square, not the glyph.
_CAPTION_GLYPH_CENTRE = 0.55
_STARTUP_ON_COLOR = _rgb(42, 130, 228)
_WORKSPACES = (
    ("image", "generation/image", "Image", "Create and edit images"),
    ("video", "generation/video", "Video", "Turn ideas into video"),
    ("model", "generation/model", "3D model", "Generate 3D assets"),
    ("genesis", "generation/genesis", "Agent Mode", "Plan and build with an assistant"),
)
_WELCOME_WIN_FLAGS = (
    imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
)


class WelcomeHub:
    """Process-once introduction; reopening is always an explicit user choice."""

    def __init__(self) -> None:
        self.visible = self._claim_process_once() and get_pref().studio_show_start_page_on_startup
        self.keyboard_owned = False
        self._position: list[float] | None = None
        self._just_opened = self.visible
        self._focus_pending = self.visible
        self._window_rect = (0.0, 0.0, 0.0, 0.0)
        self._toggle_button_rect: tuple[float, float, float, float] | None = None
        self._entrance_progress = 0.0 if self.visible else 1.0
        self._entrance_started = False
        self._entrance_tween: Tween | None = None
        self._header = PanelHeaderState()
        self.actions = StartPageActions()
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.body_rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.body_scroll = (0.0, 0.0)
        self._reset_scroll = True
        self._preference_pending = False
        self._switch_progress = 1.0 if get_pref().studio_show_start_page_on_startup else 0.0
        self._video_preview: VideoPlaybackPreview | None = None

    @staticmethod
    def _claim_process_once() -> bool:
        namespace = bpy.app.driver_namespace
        if namespace.get(PROCESS_CLAIM_KEY, False):
            return False
        namespace[PROCESS_CLAIM_KEY] = True
        return True

    def dismiss(self, *, release_video: bool = True) -> None:
        self.actions.cancel_pending()
        self._stop_entrance()
        if release_video:
            self._shutdown_video_preview()
        self.visible = False
        self.keyboard_owned = False
        self.control_rects.clear()
        self.body_rect = None
        self._just_opened = False
        self._focus_pending = False

    def _dismiss_from_draw(self, app: AIStudio) -> None:
        # The image may already be queued in this draw list. Keep its texture
        # alive through presentation; the modal action runs outside drawing.
        self.dismiss(release_video=False)
        app.schedule_action(lambda _context: self._shutdown_video_preview())

    def show(self) -> None:
        self.actions.cancel_pending()
        self._reset_scroll = True
        self.keyboard_owned = False
        self.visible = True
        self._just_opened = True
        self._focus_pending = True
        self._entrance_progress = 0.0
        self._entrance_started = False
        self._entrance_tween = None

    def _shutdown_video_preview(self) -> None:
        preview = self._video_preview
        self._video_preview = None
        if preview is not None:
            preview.shutdown()

    def _ensure_video_preview(self) -> VideoPlaybackPreview:
        preview = self._video_preview
        if preview is None:
            preview = VideoPlaybackPreview()
            self._video_preview = preview
        return preview

    def _hero_texture(self, lo: tuple[float, float], hi: tuple[float, float]) -> int:
        fallback = TexturePool.get_tex_id(_ARTWORK_ICON)
        pref = get_pref()
        source = str(getattr(pref, "welcome_page_media_source", "BUILT_IN") or "BUILT_IN")
        if source == "IMAGE":
            if self._video_preview is not None:
                self._video_preview.finish_frame()
            return self._custom_static_texture(
                getattr(pref, "welcome_page_image_path", ""), fallback,
            )

        if source == "VIDEO":
            video_path = str(getattr(pref, "welcome_page_video_path", "") or "")
            thumbnail = self._custom_static_texture(
                getattr(pref, "welcome_page_thumbnail_path", ""), fallback,
            )
            if video_path and Path(video_path).is_file():
                return self._video_path_texture(video_path, thumbnail, lo, hi)
            if self._video_preview is not None:
                self._video_preview.finish_frame()
            return thumbnail

        return self._video_path_texture(_WELCOME_VIDEO_PATH, fallback, lo, hi)

    @staticmethod
    def _custom_static_texture(path: str | Path, fallback: int) -> int:
        """Resolve a user image/poster without blocking the draw thread."""

        candidate = str(path or "")
        if not candidate or not Path(candidate).is_file():
            return fallback
        try:
            tex_id = TexturePool.get_tex_id_async(
                candidate,
                max_dimension=effects_policy.budget().thumbnail_dimension,
            )
            return fallback if TexturePool.is_placeholder_tex_id(tex_id) else tex_id
        except Exception:
            return fallback

    def _video_path_texture(
        self,
        video_path: str,
        fallback: int,
        lo: tuple[float, float],
        hi: tuple[float, float],
    ) -> int:
        mode = effects_policy.welcome_video_mode()
        requested = mode == "AUTO" or (mode == "HOVER" and mouse_hovering_rect(lo, hi))
        preview = self._ensure_video_preview() if requested else self._video_preview
        if preview is None:
            return fallback
        if requested:
            preview.mark_requested(video_path, muted=True)
        # Reconcile before resolving the texture: leaving the hover must not
        # submit a texture that finish_frame has just released.
        preview.finish_frame()
        return preview.get_tex_id(video_path, fallback)

    def toggle(self) -> None:
        if self.visible:
            self.dismiss()
        else:
            self.show()

    def set_toggle_button_rect(
        self,
        rect: tuple[float, float, float, float] | None,
    ) -> None:
        """Publish the sidebar toggle hit box for outside-click arbitration."""
        self._toggle_button_rect = rect

    def _toggle_button_hit(self, position: tuple[float, float]) -> bool:
        rect = self._toggle_button_rect
        if rect is None:
            return False
        x, y, width, height = rect
        return x <= position[0] <= x + width and y <= position[1] <= y + height

    def hit_test(self, position: tuple[float, float]) -> bool:
        x, y, width, height = self._window_rect
        return bool(
            self.visible
            and width > 0.0
            and height > 0.0
            and x <= position[0] <= x + width
            and y <= position[1] <= y + height
        )

    @staticmethod
    def _shell_hit_test(app: "AIStudio", position: tuple[float, float]) -> bool:
        """Keep shell clicks out of the welcome outside-click dismissal path."""
        try:
            x, y, width, height = app.studio_shell.win_rect
        except (AttributeError, TypeError, ValueError):
            return False
        return bool(
            width > 0.0
            and height > 0.0
            and x <= position[0] <= x + width
            and y <= position[1] <= y + height
        )

    def _ensure_entrance_animation(self, app: "AIStudio") -> None:
        if effects_policy.reduced_motion():
            self._stop_entrance()
            self._entrance_started = True
            return
        if self._entrance_started:
            return
        self._entrance_started = True
        animation_system = app.animation_system
        if animation_system is None:
            self._entrance_progress = 1.0
            return
        tween = Tween(
            0.0,
            1.0,
            duration=_WELCOME_ENTER_DURATION,
            easing=Easing.ease_out_quad,
            on_update=self._set_entrance_progress,
        ).on_complete(lambda: self._set_entrance_progress(1.0))
        self._entrance_tween = animation_system.add(tween)

    def _set_entrance_progress(self, value: float) -> None:
        self._entrance_progress = max(0.0, min(1.0, float(value)))

    def _stop_entrance(self) -> None:
        tween = self._entrance_tween
        if tween is not None:
            tween.stop()
        self._entrance_tween = None
        self._entrance_progress = 1.0

    @staticmethod
    def _usable_rect(app: AIStudio) -> ViewportSafeRect:
        """Prefer the scene gap, widening over right tools before shrinking controls."""
        safe = get_viewport_safe_rect(app.screen_width, app.screen_height,
                                     app.screen_scale, area_origin=True)
        unit = ui_unit(app.screen_scale)
        gap = 12.0 * unit
        shell_x, _shell_y, shell_w, _shell_h = app.studio_shell.win_rect
        left = min(safe.x_max, max(safe.x_min, shell_x + shell_w + gap)) if shell_w else safe.x_min + gap
        right = safe.x_max - gap
        sidebar_x, _sidebar_y, sidebar_w, _sidebar_h = app.sidebar_panel.win_rect
        if sidebar_w > 0 and sidebar_x - gap - left >= 380 * unit:
            right = min(right, sidebar_x - gap)
        # An overlay may cover tool content in a split editor, but never scales
        # down its text/hit targets merely to preserve empty viewport space.
        if right - left < 320 * unit:
            left = max(safe.x_min + gap, right - min(440 * unit, safe.width - gap * 2))
        return ViewportSafeRect(left, safe.y_min + gap,
                                max(left + 1.0, right), max(safe.y_min + gap + 1.0, safe.y_max - gap))

    @staticmethod
    def _layout(app: AIStudio, safe: ViewportSafeRect) -> tuple[tuple[float, float], float]:
        unit = ui_unit(app.screen_scale)
        width = min(640 * unit, safe.width)
        rows = 2 if width - 40 * unit >= 420 * unit else 4
        art = min(280 * unit, max(155 * unit, width * .44))
        height = art + (rows * 82 + 186) * unit
        return (width, min(height, safe.height)), unit

    def _position_in_safe(
        self, size: tuple[float, float], safe: ViewportSafeRect,
    ) -> tuple[float, float]:
        return center_pos_in_safe(size, safe) if self._position is None else clamp_pos(tuple(self._position), size, safe)

    def horizontal_bounds(self, app: AIStudio) -> tuple[float, float]:
        """Share the welcome placement, including a retained drag position."""
        safe = self._usable_rect(app)
        size, _unit = self._layout(app, safe)
        x, _y = self._position_in_safe(size, safe)
        return x, x + size[0]

    def draw(self, app: AIStudio) -> None:
        self.control_rects.clear()
        self.body_rect = None
        self.keyboard_owned = False
        if not self.visible:
            self._shutdown_video_preview()
            return
        self._ensure_entrance_animation(app)
        safe = self._usable_rect(app)
        if safe.width <= 1.0 or safe.height <= 1.0:
            self._shutdown_video_preview()
            return
        size, unit = self._layout(app, safe)
        pos = self._position_in_safe(size, safe)
        self._position = [pos[0], pos[1]]
        progress = max(0.0, min(1.0, self._entrance_progress))
        offset_y = _WELCOME_ENTER_OFFSET[1] * (1.0 - progress)
        imgui.set_next_window_pos((pos[0], pos[1] + offset_y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        popup_open = imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID)
        if self._focus_pending and not popup_open and not imgui.is_any_item_active():
            imgui.set_next_window_focus()
            self._focus_pending = False
        scope = push_shell_window(window_bg=(0.0, 0.0, 0.0, 0.0), include_table_layout=False)
        imgui.push_style_var(imgui.StyleVar.ALPHA, imgui.get_style().alpha * (.04 + .96 * progress))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        opened = imgui.begin("##BlenderAIStudioWelcomeHub", False, _WELCOME_WIN_FLAGS)[0]
        try:
            if opened:
                window_pos, window_size = imgui.get_window_pos(), imgui.get_window_size()
                self._window_rect = (float(window_pos[0]), float(window_pos[1]),
                                     float(window_size[0]), float(window_size[1]))
                opening = self._just_opened
                self._just_opened = False
                self._draw_contents(app, unit, safe)
                mouse_pos = imgui.get_mouse_pos()
                clicked_outside = (self.visible and not opening and not popup_open
                    and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                    and not self._toggle_button_hit(mouse_pos) and not self.hit_test(mouse_pos)
                    and not self._shell_hit_test(app, mouse_pos))
                self.keyboard_owned = (not popup_open and
                    imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS))
                escape = self.keyboard_owned and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE)
                if clicked_outside or escape:
                    self._dismiss_from_draw(app)
        finally:
            imgui.end()
            imgui.pop_style_var(3)
            scope.pop()

    def _record(self, key: str) -> None:
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))

    def _hint(self, key: str, text: str) -> None:
        if hover_delay_elapsed(self._header, key, imgui.is_item_hovered(), BLENDER_TOOLTIP_DELAY_MS):
            request_item_tooltip(text)

    def _draw_contents(self, app: AIStudio, scale: float, safe: ViewportSafeRect) -> None:
        unit = scale
        theme = get_theme()
        x, y, width, height = self._window_rect
        draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height),
                            theme=theme, unit=unit, rounding=theme.radius.window * unit)
        # Artwork gives the page its identity while the controls retain their
        # normal interface scale. Short hosts reduce artwork before scrolling.
        art_height = min(280 * unit, max(155 * unit, width * .44), max(100 * unit, height * .44))
        self._draw_hero(app, unit, theme, art_height, safe)
        if not self.visible:
            return
        inset = 20 * unit
        footer_height = 56 * unit
        origin = (x + inset, y + art_height + 18 * unit)
        content_width = max(1.0, width - inset * 2)
        content_height = max(1.0, y + height - footer_height - 12 * unit - origin[1])
        imgui.set_cursor_screen_pos(origin)
        self.body_rect = (origin, (origin[0] + content_width, origin[1] + content_height))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (10 * unit, 10 * unit))
        imgui.push_font(app.font_manager.medium_font, 16 * unit)
        try:
            shown = imgui.begin_child("##StartPageBody", (content_width, content_height))
            try:
                if self._reset_scroll:
                    imgui.set_scroll_y(0.0)
                    self._reset_scroll = False
                if shown:
                    self._draw_body(app, unit, theme)
                self.body_scroll = imgui.get_scroll_y(), imgui.get_scroll_max_y()
            finally:
                imgui.end_child()
            imgui.set_cursor_screen_pos((x + inset, y + height - footer_height))
            self._draw_startup(app, unit, theme, content_width)
        finally:
            imgui.pop_font()
            imgui.pop_style_var()

    @staticmethod
    def _cover_uv(width: float, height: float) -> tuple[tuple[float, float], tuple[float, float]]:
        aspect = width / max(1.0, height)
        source_aspect = 16.0 / 9.0
        if source_aspect > aspect:
            crop = (1.0 - aspect / source_aspect) * .5
            return (crop, 0.0), (1.0 - crop, 1.0)
        crop = (1.0 - source_aspect / aspect) * .5
        return (0.0, crop), (1.0, 1.0 - crop)

    def _draw_hero(self, app: AIStudio, unit: float, theme: Theme,
                   height: float, safe: ViewportSafeRect) -> None:
        x, y, width, window_height = self._window_rect
        lo, hi = (x + 2 * unit, y + 2 * unit), (x + width - 2 * unit, y + height)
        self.control_rects["hero"] = lo, hi
        dl = imgui.get_window_draw_list()
        uv_lo, uv_hi = self._cover_uv(hi[0] - lo[0], hi[1] - lo[1])
        tex_id = self._hero_texture(lo, hi)
        dl.add_image_rounded(tex_id, lo, hi, uv_lo, uv_hi,
                             imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)),
                             max(0.0, theme.radius.window * unit - 2 * unit),
                             imgui.DrawFlags.ROUND_CORNERS_TOP)
        self._draw_identity_capsule(app, dl, unit, lo, hi, theme)
        text_x = x + 22 * unit
        title = self._welcome_identity_text()
        title_size = 30 * unit if width >= 480 * unit else 25 * unit
        imgui.push_font(app.font_manager.heavy_font, title_size)
        try:
            title_height = imgui.calc_text_size(title)[1]
        finally:
            imgui.pop_font()
        band_height = min(height, title_height + 48 * unit)
        band_y = hi[1] - band_height
        dl.add_rect_filled((lo[0], band_y), hi, imgui.get_color_u32((.02, .024, .03, .68)))
        imgui.push_font(app.font_manager.medium_font, 14 * unit)
        try:
            dl.add_text((text_x, band_y + 12 * unit), imgui.get_color_u32((1., 1., 1., .86)), _T("WELCOME BACK"))
        finally:
            imgui.pop_font()
        imgui.push_font(app.font_manager.heavy_font, title_size)
        try:
            draw_ellipsized_text(
                dl,
                (text_x, band_y + 30 * unit),
                (x + width - 22 * unit, hi[1] - 6 * unit),
                title,
                (1.0, 1.0, 1.0, 1.0),
            )
        finally:
            imgui.pop_font()
        # Split the artwork's drag target around the close control; no two
        # invisible items overlap, so dragging can never consume close clicks.
        reserve = 60 * unit
        drag_regions = ((lo, (hi[0] - reserve, lo[1] + reserve)),
                        ((lo[0], lo[1] + reserve), hi))
        hovered = False
        for index, (drag_lo, drag_hi) in enumerate(drag_regions):
            imgui.set_cursor_screen_pos(drag_lo)
            active_hover, delta = draw_window_drag_handle("##WelcomeArtworkDrag" + str(index),
                (max(1.0, drag_hi[0] - drag_lo[0]), max(1.0, drag_hi[1] - drag_lo[1])))
            hovered = hovered or active_hover
            if index == 1:
                self._record("header_drag")
            if delta != (0.0, 0.0):
                self._position = list(clamp_pos((x + delta[0], y + delta[1]), (width, window_height), safe))
        if hover_delay_elapsed(self._header, "artwork", hovered, BLENDER_TOOLTIP_DELAY_MS):
            request_item_tooltip(_T("Drag to move"))
        imgui.set_cursor_screen_pos((hi[0] - 48 * unit, lo[1] + 12 * unit))
        if draw_header_close_button("##WelcomeDismiss", 36 * unit, theme=theme):
            self._dismiss_from_draw(app)
        self._record("header_close")
        self._hint("close", _T("Close welcome page"))

    @staticmethod
    def _welcome_identity_text() -> str:
        """Return the identity shown in the welcome hero's account capsule."""
        account = Account.get_instance()
        nickname = str(account.nickname or "").strip()
        try:
            logged_in = account.is_logged_in()
        except (AttributeError, TypeError):
            # Keep the presentation usable with lightweight account hosts used
            # by startup tests and older embedded account adapters.
            logged_in = bool(account.logged_in)
        if not logged_in or not nickname:
            nickname = _T("Adventurer")
        return nickname

    @staticmethod
    def _draw_identity_capsule(
        app: AIStudio,
        dl: imgui.DrawList,
        unit: float,
        lo: tuple[float, float],
        hi: tuple[float, float],
        theme: Theme,
    ) -> None:
        """Draw the fixed product identity as a compact static capsule.

        The capsule leads with the Tripo brand mark and keeps the close
        control's 36-unit footprint. The surface is deliberately static: the
        welcome page does not add a moving pattern or decorative overlay over
        the artwork. The user identity belongs to the hero band below.
        """
        top = lo[1] + 12 * unit
        capsule_height = 36 * unit
        left = lo[0] + 12 * unit
        padding = 12 * unit
        icon_size = 22 * unit
        icon_gap = 9 * unit
        text = _T("infHeartOS by Tripo")
        app.font_manager.push_h1_font(18 * unit)
        try:
            text_width = max(1.0, imgui.calc_text_size(text)[0])
        finally:
            app.font_manager.pop_font()
        # Two spare units keep the last glyph's antialiased edge off the clip.
        preferred_width = padding * 2 + icon_size + icon_gap + text_width + 2 * unit
        max_right = hi[0] - 60 * unit
        right = min(left + preferred_width, max_right)
        right = max(left + 1.0, right)
        bottom = top + capsule_height
        radius = capsule_height * .5
        capsule_lo, capsule_hi = (left, top), (right, bottom)
        draw_smooth_rect_filled(
            dl, capsule_lo, capsule_hi,
            imgui.get_color_u32(theme.palette.surface_raised), radius,
            target="surfaces",
        )
        stroke = theme.controls.window.stroke
        thickness = max(1.0, stroke.thickness * unit)
        if stroke.outer:
            draw_smooth_rect(
                dl, capsule_lo, capsule_hi, imgui.get_color_u32(stroke.outer),
                radius, thickness, target="surfaces",
            )
        if stroke.inner:
            inset = thickness
            draw_smooth_rect(
                dl,
                (left + inset, top + inset),
                (right - inset, bottom - inset),
                imgui.get_color_u32(stroke.inner),
                max(0.0, radius - inset), thickness, target="surfaces",
            )
        icon_lo = (left + padding, top + (capsule_height - icon_size) * .5)
        dl.add_image(
            TexturePool.get_tex_id(_IDENTITY_ICON),
            icon_lo,
            (icon_lo[0] + icon_size, icon_lo[1] + icon_size),
        )
        app.font_manager.push_h1_font(18 * unit)
        try:
            font_px = imgui.get_font_size()
            text_top = (top + bottom) * .5 - font_px * _CAPTION_GLYPH_CENTRE
            draw_ellipsized_text(
                dl,
                (icon_lo[0] + icon_size + icon_gap, text_top),
                (right - padding, bottom),
                text,
                theme.palette.text,
                (0.0, 0.0),
            )
        finally:
            app.font_manager.pop_font()

    def _draw_body(self, app: AIStudio, unit: float, theme: Theme) -> None:
        width = imgui.get_content_region_avail()[0]
        imgui.text(_T("Choose a workspace"))
        imgui.dummy((0.0, 2 * unit))
        columns = 2 if width >= 420 * unit else 1
        tile_width = (width - (columns - 1) * 10 * unit) / columns
        for index, (key, icon, title, description) in enumerate(_WORKSPACES):
            if columns == 2 and index % 2:
                imgui.same_line()
            if action_tile("##StartWorkspace:" + key, _T(title), _T(description),
                           icon=icon, size=(tile_width, 72 * unit), unit=unit, theme=theme,
                           icon_fill=workspace_navigation_fill(theme, key)):
                self.actions.navigate(app, key)
            self._record("mode:" + key)
            self._hint("mode:" + key, _T(title) + "\n" + _T(description))
        imgui.dummy((0.0, 2 * unit))
        # Asset Library opens the same browser as the right rail's entry, with its glyph and name.
        destinations = (("training", material_icon("training"), "Training ground"),
                        ("history", material_icon("library"), "Asset Library"))
        split = width >= 360 * unit
        for index, (key, icon, label) in enumerate(destinations):
            if index and split:
                imgui.same_line()
            if scene_button("##StartPage:" + key, _T(label), icon=icon,
                            size=((width - 10 * unit) / 2 if split else width, 42 * unit), unit=unit, label_size=16):
                if key == "training":
                    self.actions.open_training(app)
                else:
                    self.actions.open_history(app)
            self._record(key)
            self._hint(key, _T(label))

    def _draw_startup(self, app: AIStudio, unit: float, theme: Theme, width: float) -> None:
        origin = tuple(imgui.get_cursor_screen_pos())
        dl = imgui.get_window_draw_list()
        dl.add_line(origin, (origin[0] + width, origin[1]), imgui.get_color_u32(theme.palette.divider), unit)
        imgui.set_cursor_screen_pos((origin[0], origin[1] + 8 * unit))
        enabled = get_pref().studio_show_start_page_on_startup
        imgui.begin_disabled(self._preference_pending)
        try:
            changed = CustomWidgets.invisible_button("##WelcomeStartupSwitch", (width, 36 * unit), sound_key="switch")
            self._record("startup")
            hovered = imgui.is_item_hovered()
            lo, hi = self.control_rects["startup"]
            target = 1.0 if enabled else 0.0
            if effects_policy.reduced_motion():
                self._switch_progress = target
            else:
                self._switch_progress += (target - self._switch_progress) * min(1.0, imgui.get_io().delta_time * 18.)
            track_width, track_height = 42 * unit, 24 * unit
            track_lo = (hi[0] - track_width, lo[1] + (hi[1] - lo[1] - track_height) * .5)
            track_hi = (hi[0], track_lo[1] + track_height)
            fill = _STARTUP_ON_COLOR if enabled else theme.palette.surface_hovered
            if hovered and not enabled:
                fill = theme.palette.border
            draw_smooth_rect_filled(dl, track_lo, track_hi, imgui.get_color_u32(fill), track_height * .5, target="controls")
            radius = 9 * unit
            cx = track_lo[0] + 12 * unit + self._switch_progress * (track_width - 24 * unit)
            dl.add_circle_filled((cx, (track_lo[1] + track_hi[1]) * .5), radius,
                                 imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)))
            draw_ellipsized_text(dl, lo, (track_lo[0] - 14 * unit, hi[1]),
                                 _T("Show welcome page on startup"), theme.palette.text_muted)
            self._hint("startup", _T("Show the welcome page the first time Studio opens in each Blender session"))
        finally:
            imgui.end_disabled()
        if changed:
            self._preference_pending = True
            def save(_context: bpy.types.Context) -> None:
                try:
                    if not app.is_closed() and not app.should_exit():
                        set_start_page_on_startup(not enabled)
                except Exception:
                    logger.exception("Cannot save start-page preference")
                    app.push_error_message(_T("Could not save the start page preference. Please try again."))
                finally:
                    self._preference_pending = False
            app.schedule_action(save)
