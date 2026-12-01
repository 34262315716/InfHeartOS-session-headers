"""Studio presentation of a newly published InfHeartOS release and its install job."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ...online_update_addon import UPDATE_STEPS, UpdateJob, UpdateService, restart_blender
from ...update_changelog import ChangelogBlock, blocks_after, release_date
from ...utils import get_addon_version, get_addon_version_str, get_pref, str_version_to_int
from ..gui.app.themes import get_theme
from ..gui.app.themes.update_presentation import UpdatePresentationColors, update_presentation_colors
from ..gui.components.update_presentation import (
    ChangelogView, NoteTone, ProgressSpec, RevealSpec, ResultSpec, StepState, UpdateChip, UpdateFonts,
    UpdateStep, appear, draw_bottom_fade, draw_changelog, draw_primary_pulse, draw_progress, draw_result,
    draw_reveal, layout_changelog, progress_height, result_height, reveal_height,
)
from ..gui.display_scale import ui_unit
from ..gui.effects_policy import animation_time, reduced_motion
from ..gui.material_symbols import material_icon
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect, draw_smooth_rect_filled
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.scene_surfaces import draw_scene_icon, scene_button, scene_label
from ..gui.settings_surfaces import draw_settings_surface
from ..gui.window_bounds import center_pos_in_safe, get_viewport_safe_rect

if TYPE_CHECKING:
    from ..panels.app import AIStudio

_OWNER = "studio:update"
_POPUP = "###InfHeartOSUpdate"
_BURST_PERIOD = 6.0
_BURST_LEAD = .4
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_RESIZE
          | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
_STEP_LABELS = {"downloading": "Download", "verifying": "Verify", "installing": "Install"}
_STEP_ICONS = {"downloading": "download", "verifying": "verified", "installing": "install"}
_PHASE_TITLES = {"downloading": "Downloading InfHeartOS {version}",
                 "verifying": "Verifying InfHeartOS {version}", "installing": "Installing InfHeartOS {version}"}
# Versions already presented in this Blender session; reopening Studio must not replay them.
_presented: set[str] = set()


class Mode(Enum):
    REVEAL = "reveal"
    PROGRESS = "progress"
    DONE = "done"
    ERROR = "error"


@dataclass(frozen=True)
class _FooterButton:
    key: str
    label: str
    icon: str = ""
    primary: bool = False
    danger: bool = False
    enabled: bool = True


def job_mode(job: UpdateJob) -> Mode:
    if job.active:
        return Mode.PROGRESS
    if job.phase == "done":
        return Mode.DONE
    if job.phase == "failed":
        return Mode.ERROR
    return Mode.REVEAL


def _megabytes(value: int) -> str:
    return f"{value / 1048576:.1f}"


def _skip_version(version: str) -> None:
    get_pref().skipped_update_version = version


def _restart(save: bool) -> None:
    if save:
        try:
            bpy.ops.wm.save_mainfile()
        except RuntimeError as error:
            # Blender's own quit prompt still protects the file when saving fails.
            logger.error(f"Saving before restart failed: {error}")
    restart_blender()


class UpdateWindow:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.visible = False
        self.keyboard_owned = False
        self.backgrounded = False
        self._open_requested = False
        self._close_requested = False
        self._auto_checked = False
        self._mode = Mode.REVEAL
        self._mode_start = 0.0
        self._burst_start = 0.0
        self._expanded = False
        self._start_error = ""
        self._header_state = PanelHeaderState()
        self._views_key: tuple[tuple[ChangelogBlock, ...], bool, str, str, str] | None = None
        self._views: tuple[ChangelogView, ...] = ()
        self.rect: tuple[float, float, float, float] | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}

    # --- state ------------------------------------------------------------

    @staticmethod
    def latest_version() -> str:
        latest = UpdateService.get_last_version_data()
        return latest["version"] if latest else ""

    @property
    def pending_dot(self) -> bool:
        """A newer release waits for the user, or an installed one waits for a restart."""
        job = UpdateService.job
        if job.phase == "done":
            return not self.visible
        if job.active or self.visible or not UpdateService.is_update_available():
            return False
        return UpdateService.is_force_update() or self.latest_version() != get_pref().skipped_update_version

    @property
    def background_job(self) -> UpdateJob | None:
        """The running job when its window is hidden; the header shows it as a ring chip."""
        job = UpdateService.job
        return job if job.active and not self.visible else None

    def tick(self) -> None:
        job = UpdateService.job
        if self.backgrounded and job.phase in {"done", "failed"}:
            self.backgrounded = False
            self.open()
        elif self.backgrounded and not job.active:
            self.backgrounded = False
        if not self._auto_checked and UpdateService.version_info is not None and not UpdateService.is_refreshing:
            self._auto_checked = True
            version = self.latest_version()
            pref = get_pref()
            # A required update ignores skip, the reveal switch and this session's earlier reveal.
            forced = UpdateService.is_force_update()
            if (job.phase == "idle" and version and UpdateService.is_update_available()
                    and (forced or version not in _presented and pref.update_reveal_enabled
                         and version != pref.skipped_update_version)):
                _presented.add(version)
                self.open()

    def open(self) -> None:
        if self.visible:
            return
        self.visible = True
        self.backgrounded = False
        self._open_requested = True
        self._mode_start = -1.0

    def close(self) -> None:
        self.visible = False
        self._close_requested = True
        if UpdateService.test_mode and not UpdateService.job.active and not self.backgrounded:
            # A test update never installed anything, so no restart is pending.
            UpdateService.job.reset()
            UpdateService.test_mode = False
        self.suspend()

    def suspend(self) -> None:
        self.keyboard_owned = False
        self.rect = None
        self.control_rects.clear()
        self.app.overlay_manager.invalidate_owner(_OWNER)

    def shutdown(self) -> None:
        self.close()

    def _dismiss(self) -> None:
        """Header close and ESC: the least destructive action for each mode."""
        job = UpdateService.job
        if self._mode is Mode.PROGRESS:
            self.backgrounded = True
        elif self._mode is Mode.ERROR:
            job.reset()
        self.close()

    def _action(self, key: str) -> None:
        job = UpdateService.job
        version = self.latest_version()
        if key == "skip":
            self.app.schedule_action(lambda _context: _skip_version(version))
            self.close()
        elif key in {"later", "restart_later", "close"}:
            if key == "close":
                job.reset()
            self.close()
        elif key in {"update", "retry"}:
            job.reset()
            try:
                UpdateService.start_update(version)
                self._start_error = ""
            except ValueError as error:
                self._start_error = str(error)
                logger.warning(self._start_error)
                UpdateService.update_addon_version_info()
        elif key == "cancel":
            if job.cancel():
                job.reset()
        elif key == "background":
            self.backgrounded = True
            self.close()
        elif key == "copy":
            imgui.set_clipboard_text(self._diagnostics(job))
        elif key in {"restart", "save_restart"}:
            save = key == "save_restart"
            self.app.schedule_action(lambda _context: _restart(save))

    @staticmethod
    def _diagnostics(job: UpdateJob) -> str:
        lines = [f"InfHeartOS {get_addon_version_str()} -> {job.version}", f"phase: {job.phase}"]
        if job.error:
            lines.append(f"error: {job.error}")
        lines.extend(f"[{line.level}] {line.text}" for line in job.lines)
        return "\n".join(lines)

    # --- draw -------------------------------------------------------------

    def _layout(self, mode: Mode, unit: float) -> tuple[tuple[float, float], tuple[float, float]]:
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        left, right = self.app.welcome_hub.horizontal_bounds(self.app)
        size = (
            max(1.0, min(620 * unit, safe.width - 32 * unit, right - left)),
            max(1.0, min((700 if mode is Mode.REVEAL else 540) * unit, safe.height - 48 * unit)),
        )
        _x, y = center_pos_in_safe(size, safe)
        return ((left + right - size[0]) * .5, y), size

    def draw(self) -> None:
        self.keyboard_owned = False
        self.rect = None
        self.control_rects.clear()
        if self._open_requested:
            self.app.request_keyboard_focus()
            imgui.open_popup(_POPUP)
            self._open_requested = False
        if self._close_requested:
            self._close_requested = False
            if imgui.is_popup_open(_POPUP):
                # Closing needs the popup on the stack; reopen-close keeps ImGui's state consistent.
                self._close_popup()
        if not self.visible or not imgui.is_popup_open(_POPUP):
            self.visible = self.visible and imgui.is_popup_open(_POPUP)
            self.app.overlay_manager.invalidate_owner(_OWNER)
            return
        mode = job_mode(UpdateService.job)
        if mode is Mode.REVEAL and not (UpdateService.test_mode or UpdateService.is_update_available()):
            self.close()
            self._close_popup()
            return
        now = imgui.get_time()
        if mode is not self._mode or self._mode_start < 0.0:
            self._mode, self._mode_start = mode, animation_time(now)
            self._burst_start = self._mode_start
        t = None if reduced_motion() else max(0.0, animation_time(now) - self._mode_start)
        unit = ui_unit(self.app.screen_scale)
        pos, size = self._layout(mode, unit)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        imgui.set_next_window_pos(pos, imgui.Cond.ALWAYS)
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (18 * unit, 16 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 12 * unit))
        imgui.push_style_var(imgui.StyleVar.POPUP_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window * unit)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, theme.radius.window * unit)
        imgui.push_style_color(imgui.Col.POPUP_BG, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)
        try:
            opened = imgui.begin_popup_modal(_POPUP, False, _FLAGS)[0]
            if not opened:
                self.visible = False
                return
            try:
                x, y = imgui.get_window_pos()
                width, height = imgui.get_window_size()
                self.rect = x, y, width, height
                draw_settings_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height),
                                      radius=theme.radius.window * unit, fill=theme.palette.surface,
                                      edge=theme.palette.border, thickness=unit)
                self.app.overlay_manager.register_current_window(level=OverlayLevel.MODAL, owner=_OWNER)
                self.keyboard_owned = bool(imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS))
                if self.keyboard_owned and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    self._dismiss()
                else:
                    self._draw_contents(mode, unit, t)
                if not self.visible:
                    imgui.close_current_popup()
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_color(2)
            imgui.pop_style_var(6)

    def _close_popup(self) -> None:
        if imgui.begin_popup_modal(_POPUP, False, _FLAGS)[0]:
            imgui.close_current_popup()
            imgui.end_popup()

    def _draw_contents(self, mode: Mode, unit: float, t: float | None) -> None:
        titles = {Mode.REVEAL: ("New release", "NEW RELEASE"), Mode.PROGRESS: ("Updating", "UPDATING"),
                  Mode.DONE: ("Update complete", "COMPLETED"), Mode.ERROR: ("Update failed", "UPDATE FAILED")}
        title, label = titles[mode]
        result = draw_panel_header(self.app.font_manager, self._header_state, "UpdateHeader", title,
                                   material_icon("update"), label=_T(label), compact=True)
        rect = result.close_rect
        self.control_rects["close"] = (rect[0], rect[1]), (rect[0] + rect[2], rect[1] + rect[3])
        if result.closed:
            self._dismiss()
            return
        fonts = UpdateFonts.from_manager(self.app.font_manager)
        colors = update_presentation_colors()
        footer_h = 34 * unit
        width, available = imgui.get_content_region_avail()
        body_h = max(1.0, available - footer_h - imgui.get_style().item_spacing[1])
        if mode is Mode.REVEAL:
            buttons = self._draw_reveal(width, body_h, fonts, colors, unit, t)
        else:
            buttons = self._draw_state(mode, width, body_h, fonts, colors, unit, t)
        self._draw_footer(buttons, width, footer_h, colors, unit, t if mode is Mode.REVEAL else None)

    # --- reveal -----------------------------------------------------------

    def _changelog_views(self) -> tuple[ChangelogView, ...]:
        blocks = UpdateService.changelog()
        latest, current = _T("Latest"), _T("Current version")
        key = (blocks, self._expanded, latest, current, self.latest_version())
        if key != self._views_key:
            installed = tuple(get_addon_version())
            shown = blocks if self._expanded else blocks_after(blocks, installed)
            newest = shown[0].version if shown else None
            self._views = tuple(ChangelogView(
                block.label, block.date,
                tuple(text for text, on in ((latest, block.version is not None and block.version == newest),
                                            (current, block.version == installed)) if on),
                block.entries) for block in shown)
            self._views_key = key
        return self._views

    def _reveal_spec(self) -> RevealSpec:
        latest = UpdateService.get_last_version_data() or {}
        version = latest.get("version", "")
        blocks = UpdateService.changelog()
        installed = tuple(get_addon_version())
        chips: list[UpdateChip] = []
        if UpdateService.is_force_update():
            chips.append(UpdateChip(_T("Required update")))
        date = release_date(blocks, str_version_to_int(version)) if version else ""
        if date:
            chips.append(UpdateChip(_T("Released {date}").format(date=date)))
        newer = sum(1 for block in blocks_after(blocks, installed) if block.version is not None)
        if newer > 1:
            chips.append(UpdateChip(_T("Includes {count} releases").format(count=newer)))
        if latest.get("fileSize"):
            chips.append(UpdateChip(_T("Package {size} MB").format(size=_megabytes(latest["fileSize"]))))
        if latest.get("sha256"):
            chips.append(UpdateChip(_T("SHA-256 verified"), ok=True))
        current = "v" + get_addon_version_str().lstrip("vV")
        return RevealSpec("INFHEARTOS · " + _T("New version ready"), version, (
            (_T("Current") + " ", False), (current, True), ("  →  ", False),
            (_T("Latest") + " ", False), ("v" + version.lstrip("vV"), True)), tuple(chips))

    def _draw_reveal(self, width: float, body_h: float, fonts: UpdateFonts, colors: UpdatePresentationColors,
                     unit: float, t: float | None) -> tuple[tuple[_FooterButton, ...], str, _FooterButton | None]:
        dl = imgui.get_window_draw_list()
        origin = tuple(imgui.get_cursor_screen_pos())
        hero_h = min(reveal_height(unit), body_h)
        if imgui.invisible_button("##UpdateHero", (width, hero_h)):
            # Skip the ring delay so a click bursts at once.
            self._burst_start = animation_time(imgui.get_time()) - _BURST_LEAD
        self.control_rects["hero"] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        burst = None
        if t is not None:
            burst = animation_time(imgui.get_time()) - self._burst_start
            if burst > _BURST_PERIOD:
                self._burst_start += _BURST_PERIOD * (burst // _BURST_PERIOD)
                burst = animation_time(imgui.get_time()) - self._burst_start
        draw_reveal(dl, origin, width, self._reveal_spec(), fonts, colors, unit, t, burst)

        alpha, dy = appear(t, 1.3, unit)
        all_blocks = UpdateService.changelog()
        newer = blocks_after(all_blocks, tuple(get_addon_version()))
        row = tuple(imgui.get_cursor_screen_pos())
        row_h = 24 * unit
        scene_label(dl, (row[0], row[1] + dy), (row[0] + width * .6, row[1] + row_h + dy), _T("What's new"),
                    unit=unit, size=15, color=(*colors.text[:3], colors.text[3] * alpha))
        if len(all_blocks) > len(newer):
            toggle = _T("Collapse") if self._expanded else _T("Show all")
            toggle_w = 110 * unit
            imgui.set_cursor_screen_pos((row[0] + width - toggle_w, row[1]))
            if imgui.invisible_button("##UpdateChangelogToggle", (toggle_w, row_h)):
                self._expanded = not self._expanded
            hovered = imgui.is_item_hovered()
            self.control_rects["toggle"] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            tint = colors.accent_hi if hovered else colors.accent
            scene_label(dl, (row[0] + width - toggle_w, row[1] + dy), (row[0] + width - 22 * unit, row[1] + row_h + dy),
                        toggle, unit=unit, size=13, color=(*tint[:3], tint[3] * alpha), align=(1.0, .5))
            icon_x = row[0] + width - 20 * unit
            draw_scene_icon(dl, (icon_x, row[1] + dy), (icon_x + 20 * unit, row[1] + row_h + dy),
                            material_icon("collapse" if self._expanded else "expand"), (18 * unit, 18 * unit),
                            (*tint[:3], tint[3] * alpha))
        imgui.set_cursor_screen_pos((row[0], row[1] + row_h + 8 * unit))

        card_lo = tuple(imgui.get_cursor_screen_pos())
        card_h = max(1.0, origin[1] + body_h - card_lo[1])
        card_hi = (card_lo[0] + width, card_lo[1] + card_h)
        radius = 12 * unit
        draw_smooth_rect_filled(dl, card_lo, card_hi, imgui.get_color_u32((*colors.raised[:3], colors.raised[3] * alpha)),
                                radius, target="surfaces")
        draw_smooth_rect(dl, card_lo, card_hi, imgui.get_color_u32((*colors.edge[:3], colors.edge[3] * alpha)),
                         radius, unit, target="surfaces")
        pad = 16 * unit
        imgui.set_cursor_screen_pos((card_lo[0] + pad, card_lo[1] + 6 * unit))
        inner_w = width - pad * 2
        if imgui.begin_child("##UpdateChangelog", (inner_w, max(1.0, card_h - 12 * unit)), imgui.ChildFlags.NONE,
                             imgui.WindowFlags.NO_BACKGROUND):
            views = self._changelog_views()
            child_dl = imgui.get_window_draw_list()
            if views:
                text_w = max(1.0, inner_w - imgui.get_style().scrollbar_size)
                layout = layout_changelog(views, text_w, fonts, unit)
                draw_changelog(child_dl, tuple(imgui.get_cursor_screen_pos()), layout, colors, alpha)
                imgui.dummy((text_w, layout.height + 10 * unit))
                if imgui.get_scroll_y() < imgui.get_scroll_max_y() - 1.0:
                    lo, hi = imgui.get_window_pos(), imgui.get_window_size()
                    bottom = lo[1] + hi[1]
                    draw_bottom_fade(child_dl, (lo[0], bottom - 28 * unit), (lo[0] + hi[0], bottom), colors.raised)
            else:
                lo = tuple(imgui.get_cursor_screen_pos())
                scene_label(child_dl, lo, (lo[0] + inner_w, lo[1] + 40 * unit),
                            _T("This release has no changelog."), unit=unit, size=13, color=colors.muted)
        imgui.end_child()
        imgui.set_cursor_screen_pos((origin[0], origin[1] + body_h))
        imgui.dummy((width, 0.0))

        update = _FooterButton("update", _T("Update now"), "download", primary=True)
        if UpdateService.is_force_update():
            # Required: neither postponed nor skipped; the header close still leaves for this session.
            hint = self._start_error and _T(self._start_error) or _T(
                "This update is required; install it, then restart Blender")
            return (update,), hint, None
        hint = self._start_error and _T(self._start_error) or _T("Downloads in the background; restart Blender to apply")
        return (_FooterButton("later", _T("Remind me later")), update), hint, _FooterButton("skip", _T("Skip this version"))

    # --- progress, done, error -------------------------------------------

    def _progress_spec(self, job: UpdateJob) -> ProgressSpec:
        index = UPDATE_STEPS.index(job.phase)
        steps = tuple(UpdateStep(_T(_STEP_LABELS[phase]), _STEP_ICONS[phase],
                                 StepState.DONE if i < index else StepState.ACTIVE if i == index else StepState.PENDING)
                      for i, phase in enumerate(UPDATE_STEPS))
        version = "v" + job.version.lstrip("vV")
        fraction = job.fraction
        if job.phase == "downloading":
            if job.total_bytes:
                label = f"{_megabytes(job.done_bytes)} / {_megabytes(job.total_bytes)} MB"
            else:
                label = f"{_megabytes(job.done_bytes)} MB"
            if job.speed > 0:
                label += f"  ·  {_megabytes(int(job.speed))} MB/s"
            value = f"{fraction:.0%}" if fraction is not None else ""
        else:
            label = _T({"verifying": "Verifying the package…",
                        "installing": "Installing…"}[job.phase])
            value = f"{fraction:.0%}" if fraction else ""
        note = _T("The package size and SHA-256 are verified before installing; a failure at any step leaves the "
                  "installed version unchanged.")
        return ProgressSpec(version, _T(_PHASE_TITLES[job.phase]).format(version=version),
                            _T("Keep using Blender; the update runs in the background"), steps, fraction,
                            label, value, note,
                            logs=tuple((_T(line.text), line.level == "ERROR") for line in job.lines))

    def _result_spec(self, mode: Mode, job: UpdateJob) -> ResultSpec:
        version = "v" + job.version.lstrip("vV")
        if mode is Mode.DONE:
            message = _T("Finished in {seconds} s · Restart Blender to use the new version").format(
                seconds=max(1, round(job.elapsed)))
            if bpy.data.is_dirty:
                message += "\n" + _T("The current file has unsaved changes.")
            return ResultSpec(True, _T("Updated to {version}").format(version=version), message)
        reason = _T(job.error) if job.error else _T("Unknown error")
        details = tuple((("✗ " if line.level == "ERROR" else "✓ ") + _T(line.text), line.level == "ERROR")
                        for line in job.lines)
        return ResultSpec(False, _T("The update was not installed"),
                          reason + "\n" + _T("The installed version was not modified."), details)

    def _draw_state(self, mode: Mode, width: float, body_h: float, fonts: UpdateFonts,
                    colors: UpdatePresentationColors, unit: float,
                    t: float | None) -> tuple[tuple[_FooterButton, ...], str, _FooterButton | None]:
        job = UpdateService.job
        if imgui.begin_child("##UpdateState", (width, body_h), imgui.ChildFlags.NONE, imgui.WindowFlags.NO_BACKGROUND):
            dl = imgui.get_window_draw_list()
            inner = max(1.0, imgui.get_content_region_avail()[0])
            origin = tuple(imgui.get_cursor_screen_pos())
            if mode is Mode.PROGRESS:
                spec = self._progress_spec(job)
                height = progress_height(spec, inner, fonts, unit)
                top = origin[1]
                draw_progress(dl, (origin[0], top), inner, spec, fonts, colors, unit, t)
            else:
                result = self._result_spec(mode, job)
                height = result_height(result, inner, fonts, unit)
                top = origin[1] + max(0.0, (body_h - height) * .4)
                draw_result(dl, (origin[0], top), inner, result, fonts, colors, unit, t)
            imgui.dummy((inner, top - origin[1] + height))
        imgui.end_child()
        if mode is Mode.PROGRESS:
            return ((_FooterButton("background", _T("Run in background")),), "",
                    _FooterButton("cancel", _T("Cancel update"), danger=True,
                                  enabled=job.phase == "downloading"))
        if mode is Mode.DONE:
            save = bool(bpy.data.is_dirty and bpy.data.filepath)
            primary = (_FooterButton("save_restart", _T("Save and restart"), "save", primary=True) if save
                       else _FooterButton("restart", _T("Restart now"), "restart", primary=True))
            return ((_FooterButton("restart_later", _T("Restart later")), primary),
                    _T("Or restart later; the new version applies the next time Blender starts"), None)
        return ((_FooterButton("close", _T("Close")), _FooterButton("retry", _T("Retry"), "restart", primary=True)),
                _T("If this keeps happening, check the network settings"),
                _FooterButton("copy", _T("Copy diagnostics"), "copy"))

    # --- footer -----------------------------------------------------------

    def _draw_footer(self, footer: tuple[tuple[_FooterButton, ...], str, _FooterButton | None], width: float,
                     height: float, colors: UpdatePresentationColors, unit: float, t: float | None) -> None:
        right, hint, left = footer
        origin = tuple(imgui.get_cursor_screen_pos())
        gap = 10 * unit
        # scene_button draws its label with the current font at label_size * unit.
        imgui.push_font(imgui.get_font(), 13 * unit)
        try:
            def button_width(button: _FooterButton) -> float:
                return imgui.calc_text_size(button.label)[0] + (72 if button.icon else 36) * unit

            pressed = ""
            cursor = origin[0]
            if left is not None:
                w = button_width(left)
                imgui.set_cursor_screen_pos((cursor, origin[1]))
                if scene_button(f"##Update_{left.key}", left.label, icon=material_icon(left.icon) if left.icon else "",
                                size=(w, height), unit=unit, enabled=left.enabled, danger=left.danger,
                                label_size=13):
                    pressed = left.key
                self.control_rects[left.key] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                cursor += w + gap
            end = origin[0] + width
            placed: list[tuple[_FooterButton, float, float]] = []
            for button in reversed(right):
                w = button_width(button)
                end -= w
                placed.append((button, end, w))
                end -= gap
            if hint and end - cursor > 40 * unit:
                scene_label(imgui.get_window_draw_list(), (cursor + 4 * unit, origin[1]), (end - 4 * unit, origin[1] + height),
                            hint, unit=unit, size=12, color=colors.muted)
            for button, x, w in reversed(placed):
                imgui.set_cursor_screen_pos((x, origin[1]))
                if scene_button(f"##Update_{button.key}", button.label,
                                icon=material_icon(button.icon) if button.icon else "", size=(w, height), unit=unit,
                                enabled=button.enabled, primary=button.primary, danger=button.danger, label_size=13,
                                sound_key="confirm" if button.primary else None):
                    pressed = button.key
                lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                self.control_rects[button.key] = lo, hi
                if button.primary:
                    draw_primary_pulse(imgui.get_window_draw_list(), lo, hi, get_theme().radius.pill * unit,
                                       colors, unit, t)
        finally:
            imgui.pop_font()
        imgui.set_cursor_screen_pos((origin[0], origin[1] + height))
        imgui.dummy((width, 0.0))
        if pressed:
            self._action(pressed)
