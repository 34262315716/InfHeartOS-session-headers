"""Where the Agent works, drawn in the viewport: what it looks at, reads, edits,
frames, operates and points out.

Marks, footprints and guides come from the shared presence bus
(``agent/visibility/presence.py``); geometry and timing are in
``gui/agent_marks.py`` and ``gui/guide_motion.py``; the guide frame, chip,
pointer and card are shared components in ``gui/components``. Looks, reads and
edits draw quiet guide frames in their action colors behind Studio's windows.
A guide shows only its current step: the full frame, its chip and the Agent's
pointer on top, with the guide card beside the target; other editors get the
same marks through ``agent_editor_marks`` and their tabs, search and filter
through ``editor_reveal``. A step's check (``guide_checks``) or a click on a
small Studio control marks it done: the frame, chip and card turn to the
success color and the guide moves on. In a hands-on guide ("Try it yourself"
after a demo) the user does every step: a Properties tab waits for their click,
and "Show this step" plays that step's demo while the card says so; such guides
are recorded for the conversation when they leave the screen. The demo itself
plays through ``demo_player``. The control banner, the view toast and a
collapsed guide's pill are small windows with real buttons. Drawing never
changes Blender data; editor changes and view restores run on the host timer.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from slimgui import imgui

from ..agent.visibility.actions import control_phrase, editor_label, render
from ..agent.visibility.presence import (COUNTDOWN_SECONDS, FADE, PRESENCE, REPLAY_SECONDS, Footprint, Guide,
                                         GuideCheck, GuideStep, Mark, visible_until)
from ..agent.tools.blender_scene import presence_hooks
from ..agent.tools.guide_tools import CLICK_CONTROLS, CONTROL_NAMES, guide_outcomes
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.visibility.crew import CREW
from ..agent.visibility.demo import DEMO
from .agent_editor_marks import EDITOR_MARKS, EditorMark, EditorPointer
from .agent_footprints import ACTION_ICONS, ACTION_TOKENS, footprint_text
from .demo_player import DemoPlayer
from .demo_replay import TaskReplay
from .editor_reveal import EditorReveal, RevealPlan, tab_name
from .guide_checks import check_done, check_status
from ..gui import agent_marks, effects_policy, guide_motion
from ..gui.app.style_scopes import push_shell_window
from ..gui.app.themes import get_theme
from ..gui.app.themes.guidance import guidance_colors
from ..gui.components.focus_frame import draw_guide_frame, guide_frame_extent
from ..gui.components.guide_card import (GuideCardAction, GuideCardFonts, GuideCardLabels, GuideCardSpec,
                                         GuideCardTone, draw_guide_card, guide_card_height)
from ..gui.components.guide_marks import (GuideChipSpec, GuidePointerSpec, draw_guide_chip, draw_guide_pointer,
                                          draw_guide_ripple, guide_chip_size)
from ..gui.os_header_layout import header_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.paint import draw_smooth_rect, draw_smooth_rect_filled
from ..gui.properties_tabs import tab_rect
from ..gui.scene_surfaces import (control_icon_button, draw_framed_surface, draw_scene_icon, scene_button,
                                  scene_button_width, scene_label, scene_label_width)
from ..gui.tooltip import request_item_tooltip
from ..gui.typography import CAPTION
from ..gui.window_bounds import get_scene_content_rect
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...utils import get_pref

if TYPE_CHECKING:
    from ..panels.app import AIStudio


Rect = agent_marks.Rect
Point = agent_marks.Point
Color = agent_marks.Color
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)
_CLICK_TOOLS = frozenset({"computer_click", "computer_drag", "computer_scroll"})
_WHITE = (1., 1., 1., 1.)
_CONTROL_LINGER = 1.2
# Header controls the Agent can point at, by public key, and their header rectangles.
_HEADER_KEYS = {"header.workbench": "workbench", "header.scene": "scene", "header.mode": "mode",
                "header.assets": "history"}
# A guide step's timeline, in seconds from its start: the pointer leaves the card, reaches a
# Properties tab (which then switches, or in a hands-on guide waits for the user's click), the search
# lights the row and the pointer settles.
_GLIDE_START = .25
_TAB_GLIDE = (.3, .9)
_TAB_AT = 1.22
_LABEL_AFTER_TAB = .4
_SETTLE_AFTER_TAB = .6
_SETTLE_GLIDE = .45
_EDITOR_GLIDE = (.25, .85)
_REDUCED_TAB_AT, _REDUCED_LABEL_AT = .15, .35
_CARD_WIDTH = 380.
# A step's check is read this often; a "Do it for me" run that ended waits this long for it to hold.
_CHECK_SECONDS = .2
_HELP_GRACE = 1.
# A step seen done this soon after it started was done before it was shown.
_ALREADY_DONE = .4


@dataclass(frozen=True)
class GuideTarget:
    """Where a step points, in this viewport's ImGui coordinates; other editors lie outside it."""

    rect: Rect | None
    inside: bool
    title: str
    area_key: int = 0
    ui_type: str = ""
    tab: Rect | None = None
    rest: Point | None = None
    big: bool = False
    note: str = ""
    # The Properties editor already shows the step's tab.
    tab_open: bool = False


class AgentPresence:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.control_rects: dict[str, tuple[Point, Point]] = {}
        self.debug_snapshot: dict = {}
        self._closed = False
        self._actors: dict[str, tuple[str, str]] = {}
        self._run: tuple[int, int, int] = (0, 0, 0)
        self._run_started = 0.
        # A hands-on guide: when (seconds into the run) the user opened the current step's tab.
        self._tab_opened: tuple[tuple[int, int, int], float] | None = None
        self._checked_at = 0.
        # A check's waiting text for the current run (it reads Blender's enum names once, not every frame).
        self._status_cache: tuple[tuple[int, int, int], GuideCheck, str] | None = None
        self.reveal = EditorReveal(app)
        self.demo = DemoPlayer(app)
        # The whole-task replay, in a temporary scene.
        self.replay = TaskReplay(app, self.demo)

    def close(self) -> None:
        self._closed = True
        self.control_rects = {}
        self.debug_snapshot = {}
        EDITOR_MARKS.release(id(self))
        self.reveal.close()
        self.demo.close()
        if self.replay.active:
            self.replay.close_now()
        overlays = self.app.__dict__.get("overlay_manager")
        if overlays is not None:
            for owner in ("scene:agent-presence:banner", "scene:agent-presence:toast", "scene:agent-presence:guide",
                          "scene:agent-presence:pill"):
                overlays.invalidate_owner(owner)

    # ------------------------------------------------------------------ queries

    def _actor(self, session_id: str) -> tuple[str, str]:
        """The hero of a conversation; remembered so a guide still names it after the turn ends."""
        island = self.app.__dict__.get("activity_island")
        actor = island.actor_for(session_id) if island is not None else ("", "")
        if actor[0]:
            self._actors[session_id] = actor
        return self._actors.get(session_id, actor)

    def _host_key(self) -> int:
        try:
            area = self.app.context.area
            return area.as_pointer() if area is not None else 0
        except (AttributeError, ReferenceError, RuntimeError):
            return 0

    def _blocked(self) -> bool:
        overlays = self.app.__dict__.get("overlay_manager")
        drag = self.app.__dict__.get("asset_drag")
        return bool((overlays is not None and overlays.native_popup_active)
                    or (drag is not None and drag.payload is not None))

    def _object_rect(self, name: str, unit: float) -> Rect | None:
        obj = bpy.data.objects.get(name)
        if obj is None:
            return None
        try:
            context = self.app.context
            region, view = context.region, context.region_data
            if region is None or view is None or not obj.visible_get():
                return None
            matrix = obj.matrix_world
            corners = obj.bound_box
            points = tuple(location_3d_to_region_2d(region, view, matrix @ Vector(corner)) for corner in corners)
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            return None
        pixels = tuple(self.app.region_to_imgui_position(tuple(point)) for point in points if point is not None)
        return agent_marks.bounds(pixels, pad=6 * unit)

    def _other_area(self, ui_type: str) -> bpy.types.Area | None:
        """The first editor of ``ui_type`` in this window other than Studio's own viewport."""
        try:
            host = self.app.context.area
            window = self.app.context.window
            return next((area for area in window.screen.areas if area.ui_type == ui_type and area != host), None)
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _region_rect(self, area: bpy.types.Area, kind: str = "WINDOW") -> Rect | None:
        """A region of another editor in this viewport's coordinates (outside it)."""
        try:
            region = next((item for item in area.regions if item.type == kind and item.width > 1 and item.height > 1),
                          None)
            if region is None:
                return None
            host = self.app.context.region
            scale = max(float(self.app.screen_scale), 1e-6)
            left = (region.x - host.x) / scale
            top = (host.y + host.height - (region.y + region.height)) / scale
            return left, top, region.width / scale, region.height / scale
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _to_window(self, point: Point) -> Point:
        """A point of this viewport in window pixels with a top-left origin."""
        try:
            host, window = self.app.context.region, self.app.context.window
            scale = float(self.app.screen_scale)
            return host.x + point[0] * scale, window.height - host.y - host.height + point[1] * scale
        except (AttributeError, ReferenceError, RuntimeError):
            return point

    def _from_window(self, rect: Rect) -> Rect:
        try:
            host, window = self.app.context.region, self.app.context.window
            scale = max(float(self.app.screen_scale), 1e-6)
            return ((rect[0] - host.x) / scale, (rect[1] - (window.height - host.y - host.height)) / scale,
                    rect[2] / scale, rect[3] / scale)
        except (AttributeError, ReferenceError, RuntimeError):
            return rect

    def _control_rect(self, key: str) -> Rect | None:
        app = self.app
        if key in _HEADER_KEYS:
            bounds = app.__dict__.get("_os_header_control_rects", {}).get(_HEADER_KEYS[key])
            return (bounds[0][0], bounds[0][1], bounds[1][0] - bounds[0][0], bounds[1][1] - bounds[0][1]) if bounds else None
        rect = None
        if key == "activity_island":
            island = app.__dict__.get("activity_island")
            rect = island.header_rect if island is not None else None
        elif key == "spaces":
            space_map = app.__dict__.get("space_map")
            rect = space_map.entry_rect if space_map is not None else None
        elif key == "asset_panel":
            history = app.__dict__.get("history_panel")
            rect = history.window_rect if history is not None else None
        elif key == "agent_panel":
            shell = app.__dict__.get("studio_shell")
            rect = shell.win_rect if shell is not None else None
        return tuple(rect) if rect and len(rect) == 4 and rect[2] > 0 and rect[3] > 0 else None

    def start_replay(self, session_id: str) -> bool:
        """Replay the session's latest task; says why when it cannot."""
        reason = self.replay.start(session_id)
        if reason:
            self.app.push_info_message(reason)
        return not reason

    def _draw_replay_task(self, now: float) -> None:
        """While a task replays, the replay is all the presence layer draws."""
        app = self.app
        if any(demo.status == "playing" for demo in DEMO.tracks()):
            # A demo starts: the user's scene comes back first.
            self.replay.close()
        unit = header_unit(app.screen_scale)
        reduced = effects_policy.reduced_motion(bool(get_pref().activity_island_reduce_motion))
        safe_value = get_scene_content_rect(app)
        safe = (safe_value.x_min, safe_value.y_min, safe_value.width, safe_value.height)
        self.reveal.update(None, now)
        EDITOR_MARKS.update(id(self), (), self._host_key())
        self.replay.draw(now, unit, reduced, safe, imgui.get_foreground_draw_list(),
                         top=self._below_header(safe, unit)[1] + 8 * unit)
        self.control_rects.update(self.replay.control_rects)
        self.debug_snapshot = {"replay": self.replay.debug_snapshot, "controls": dict(self.control_rects)}
        app._tag_host_redraw()

    def _below_header(self, safe: Rect, unit: float) -> Rect:
        """The safe area under the top row, so a card never covers the island or the header controls."""
        app = self.app
        bottoms = [bounds[1][1] for bounds in app.__dict__.get("_os_header_control_rects", {}).values()]
        island = app.__dict__.get("activity_island")
        if island is not None and island.header_rect:
            bottoms.append(island.header_rect[1] + island.header_rect[3])
        if island is not None and island.narration_rect:
            bottoms.append(island.narration_rect[1] + island.narration_rect[3])
        top = max([safe[1], *(bottom + 8 * unit for bottom in bottoms)])
        return safe[0], top, safe[2], max(1., safe[1] + safe[3] - top)

    # ------------------------------------------------------------------ control

    @staticmethod
    def awaiting_go() -> bool:
        """A demo step waits for the user's go-ahead (step by step): Enter lets it go."""
        return any(demo.waiting == "approve" for demo in DEMO.tracks())

    @staticmethod
    def approve_waiting() -> bool:
        """Enter: the step that has waited longest for the go-ahead goes on."""
        waiting = DEMO.awaiting()
        return waiting is not None and DEMO.approve(waiting.id) is not None

    def controlling(self) -> bool:
        """Whether the Agent operates the computer, plays a demo, heroes build at once on stage, or a replay shows;
        Esc then stops it first."""
        return (PRESENCE.active_control() is not None or any(demo.status == "playing" for demo in DEMO.tracks())
                or self.replay.active or self.demo.crew_on_stage() is not None)

    def stop_control(self) -> bool:
        """Esc while the Agent operates the computer: stop control and the run. Esc also stops a demo,
        after closing the demo's hero menu when that is open, and closes a replay."""
        if self.replay.active:
            self.replay.close()
            return True
        if self.demo.close_menu() or self.demo.stop():
            return True
        mark = PRESENCE.active_control()
        if mark is None:
            return False
        PRESENCE.cancel_control(mark.session_id)
        service = self.app.agent_panel.service
        if service.is_running(mark.session_id):
            service.stop(mark.session_id)
        self.app.push_info_message(_T("Stopped computer control"))
        return True

    # ------------------------------------------------------------------ drawing

    def draw(self) -> None:
        if self._closed:
            return
        self.control_rects = {}
        now = PRESENCE.now()
        if self.replay.active:
            self._draw_replay_task(now)
            return
        marks = PRESENCE.marks(now)
        guide = PRESENCE.guide()
        if guide is not None:
            guide = self._follow_guide(guide, now)
        self._record_ended()
        replay = PRESENCE.replaying(now)
        demo = DEMO.current()
        crew = CREW.current()
        if guide is None:
            self.reveal.forget()
        if not marks and guide is None and replay is None and demo is None and crew is None:
            self.debug_snapshot = {}
            self.demo.draw(now, 1., False, (0., 0., 0., 0.), imgui.get_foreground_draw_list(), 0, [])
            self.reveal.update(None, now)
            EDITOR_MARKS.update(id(self), (), self._host_key())
            return
        app = self.app
        pref = get_pref()
        unit = header_unit(app.screen_scale)
        reduced = effects_policy.reduced_motion(bool(pref.activity_island_reduce_motion))
        display = (0., 0., float(app.screen_width), float(app.screen_height))
        safe_value = get_scene_content_rect(app)
        safe = (safe_value.x_min, safe_value.y_min, safe_value.width, safe_value.height)
        island = app.__dict__.get("activity_island")
        anchor = island.header_rect if island is not None and island.header_rect else None
        if island is not None and island.expanded and island.detail_rect:
            anchor = island.detail_rect
        show = bool(pref.agent_scene_marks) and not self._blocked()
        host = self._host_key()
        back, front = imgui.get_background_draw_list(), imgui.get_foreground_draw_list()
        snapshot: dict = {"marks": [], "chips": [], "objects": {}, "frames": []}
        editors: list[EditorMark] = []
        stack = anchor
        chip_drawn = False
        reads: list[Mark] = []
        for mark in reversed(marks):
            snapshot["marks"].append((mark.kind, mark.running))
            if mark.kind == "control":
                stack = self._draw_control(mark, now, unit, reduced, display, safe, stack, front, back, snapshot)
                continue
            if not show:
                continue
            if mark.kind in {"observe", "screen"} and not chip_drawn:
                chip_drawn = True
                stack = self._draw_observe(mark, now, unit, reduced, safe, stack, host, back, snapshot, editors)
            elif mark.kind in {"inspect", "edit"} and mark.objects:
                reads.append(mark)
            elif mark.kind == "organize" and not mark.running:
                stack = self._draw_view_toast(mark, now, unit, safe, stack, snapshot)
        if reads:
            self._draw_activity_frames(reads, now, unit, reduced, safe, back, snapshot)
        plan = None
        blocked = self._blocked()
        if replay is not None and not blocked:
            stack = self._draw_replay(replay, now, unit, reduced, safe, stack, front, snapshot, editors)
        if guide is not None and guide.collapsed and not blocked:
            stack = self._draw_guide_pill(guide, unit, safe, stack, snapshot)
        elif guide is not None and not guide.collapsed:
            # A popup or a drag hides the guide for a moment; the editor it changed stays as it is.
            plan = (self.reveal.plan if blocked else
                    self._draw_guide(guide, now, unit, reduced, display, safe, front, snapshot, editors))
        # The demo's own hero menu is a popup too; it must not hide the demo it belongs to.
        if (demo is not None or crew is not None) and (not blocked or self.demo.menu_open):
            session_id = demo.session_id if demo is not None else crew.session_id
            portrait = self._actor(session_id)[1] if session_id else ""
            # A hero stepping aside for the user keeps off the card that guides them; heroes building at once
            # share a stage bar under the header.
            card = snapshot.get("guide", {}).get("card")
            self.demo.draw(now, unit, reduced, safe, front, speaker_texture(portrait) if portrait else 0, editors,
                           (card,) if card else (), top=self._below_header(safe, unit)[1] + 8 * unit)
            self.control_rects.update(self.demo.control_rects)
            snapshot["demo"] = self.demo.debug_snapshot
        self.reveal.update(plan, now)
        EDITOR_MARKS.update(id(self), tuple(editors), host)
        snapshot["editors"] = sorted({mark.ui_type for mark in editors})
        snapshot["controls"] = dict(self.control_rects)
        self.debug_snapshot = snapshot
        app._tag_host_redraw()

    def _pill(self, dl: imgui.DrawList, rect: Rect, text: str, color: Color, unit: float, *,
              icon: str = "", avatar: str = "", alpha: float = 1.) -> None:
        x, y, width, height = rect
        draw_smooth_rect_filled(dl, (x, y), (x + width, y + height),
                                imgui.get_color_u32((.086, .09, .106, .94 * alpha)), height * .5, target="surfaces")
        draw_smooth_rect(dl, (x, y), (x + width, y + height),
                         imgui.get_color_u32(agent_marks.with_alpha(color, alpha)), height * .5, 1.5 * unit, target="controls")
        left = x + 6 * unit
        texture = speaker_texture(avatar) if avatar else 0
        if texture:
            side = height - 8 * unit
            dl.add_image_rounded(texture, (left, y + 4 * unit), (left + side, y + 4 * unit + side), (0, 0), (1, 1),
                                 imgui.get_color_u32((1, 1, 1, alpha)), side * .5)
            left += side + 6 * unit
        if icon:
            draw_scene_icon(dl, (left, y), (left + 16 * unit, y + height), icon, (16 * unit, 16 * unit),
                            agent_marks.with_alpha(color, alpha))
            left += 22 * unit
        scene_label(dl, (left, y), (x + width - 10 * unit, y + height), text, unit=unit, size=CAPTION.px,
                    color=agent_marks.with_alpha(_WHITE, alpha))

    def _pill_size(self, text: str, unit: float, *, icon: bool = False, avatar: bool = False) -> tuple[float, float]:
        height = 32 * unit
        return (6 * unit + (height - 2 * unit if avatar else 0.) + (22 * unit if icon else 0.)
                + scene_label_width(text, unit=unit, size=CAPTION.px) + 14 * unit, height)

    def _chip(self, dl: imgui.DrawList, frame: Rect, inner: bool, spec: GuideChipSpec, unit: float, safe: Rect,
              alpha: float) -> Rect:
        font = self.app.font_manager.bold_font
        size = guide_chip_size(spec, font, unit)
        rect = guide_motion.chip_rect(frame, size, safe, 8 * unit, inner=inner)
        draw_guide_chip(dl, rect, spec, font=font, unit=unit, alpha=alpha)
        return rect

    def _draw_observe(self, mark: Mark, now: float, unit: float, reduced: bool, safe: Rect, stack: Rect | None,
                      host: int, dl: imgui.DrawList, snapshot: dict, editors: list[EditorMark]) -> Rect | None:
        alpha = agent_marks.dwell_alpha(mark.started_at, visible_until(mark) if mark.ended_at else 0., now,
                                        fade=FADE, reduced=reduced)
        if alpha <= 0:
            return stack
        actor, avatar = self._actor(mark.session_id)
        color = agent_marks.action_color("see")
        if mark.kind == "screen":
            app_name = mark.control.app if mark.control is not None else ""
            text = (_T("{actor} is looking at {app}").format(actor=actor or _T("Agent"), app=app_name) if app_name
                    else _T("{actor} is looking at the screen").format(actor=actor or _T("Agent")))
        else:
            where = _T(editor_label(mark.area_type)) if mark.area_type else _T("the whole window")
            text = _T("{actor} looked at {area}").format(actor=actor or _T("Agent"), area=where)
            # Frame this viewport when it is what the Agent saw, or the whole window.
            if not mark.area_type or mark.area_key == host or (mark.area_type == "VIEW_3D" and not mark.area_key):
                rect = agent_marks.inset(safe, 6 * unit)
                draw_guide_frame(dl, rect[:2], (rect[0] + rect[2], rect[1] + rect[3]), radius=8 * unit, unit=unit,
                                 color=color, inner=True, quiet=True, alpha=alpha)
                snapshot["frames"].append(("observe", rect))
            elif mark.area_type:
                editors.append(EditorMark(mark.area_type, mark.area_key, color, quiet=True, alpha=alpha,
                                          label=_T("{actor} looked here").format(actor=actor or _T("Agent"))))
        size = self._pill_size(text, unit, icon=True, avatar=bool(avatar))
        rect = agent_marks.banner_rect(size, safe, stack, 10 * unit)
        self._pill(dl, rect, text, color, unit, icon=ACTION_ICONS["observe"], avatar=avatar, alpha=alpha)
        snapshot["chips"].append(text)
        return rect

    def _draw_activity_frames(self, marks: list[Mark], now: float, unit: float, reduced: bool, safe: Rect,
                              dl: imgui.DrawList, snapshot: dict) -> None:
        """Quiet frames on what the Agent reads or edits; one chip per kind names them all."""
        for kind in ("edit", "inspect"):
            framed: list[tuple[str, Rect, float]] = []
            seen: set[str] = set(snapshot["objects"])
            for mark in (item for item in marks if item.kind == kind):
                alpha = agent_marks.dwell_alpha(mark.started_at, visible_until(mark) if mark.ended_at else 0., now,
                                                fade=FADE, reduced=reduced)
                if alpha <= 0:
                    continue
                for name in mark.objects[:8]:
                    if name in seen:
                        continue
                    seen.add(name)
                    rect = agent_marks.clip(self._object_rect(name, unit), safe)
                    if rect is not None:
                        framed.append((name, rect, alpha))
            if not framed:
                continue
            color = agent_marks.action_color(ACTION_TOKENS[kind])
            for name, rect, alpha in framed:
                draw_guide_frame(dl, rect[:2], (rect[0] + rect[2], rect[1] + rect[3]), radius=8 * unit, unit=unit,
                                 color=color, quiet=True, alpha=alpha)
                snapshot["objects"][name] = rect
            name, rect, alpha = framed[0]
            if kind == "inspect":
                text = (_T("Reading · {name}").format(name=name) if len(framed) == 1
                        else _T("Reading {count} objects", GUIDE_TCTX).format(count=len(framed)))
            else:
                text = (_T("Edited · {name}").format(name=name) if len(framed) == 1
                        else _T("Edited {count} objects", GUIDE_TCTX).format(count=len(framed)))
            self._chip(dl, rect, False, GuideChipSpec(text, icon=ACTION_ICONS[kind], color=color), unit, safe,
                       max(alpha for _name, _rect, alpha in framed))
            snapshot["chips"].append(text)

    def _draw_replay(self, replay: tuple[Footprint, float], now: float, unit: float, reduced: bool, safe: Rect,
                     stack: Rect | None, dl: imgui.DrawList, snapshot: dict, editors: list[EditorMark]) -> Rect | None:
        """A footprint the user asked to see again: the guide frame, its action's icon and what it did."""
        footprint, started = replay
        elapsed = now - started
        alpha = guide_motion.fade_out(elapsed - REPLAY_SECONDS, FADE)
        if alpha <= 0:
            return stack
        accent = guidance_colors().focus_edge
        kind_color = agent_marks.action_color(ACTION_TOKENS.get(footprint.kind, "think"))
        text = footprint_text(footprint)
        chip = GuideChipSpec(text, icon=ACTION_ICONS.get(footprint.kind, ""), icon_color=kind_color)
        sweep = guide_motion.sweep(elapsed, reduced=reduced)
        breath = guide_motion.breath(elapsed, reduced=reduced)
        snapshot["replay"] = dict(kind=footprint.kind, text=text, objects=list(footprint.objects))
        if footprint.kind == "observe" and footprint.area_type and footprint.area_type != "VIEW_3D":
            editors.append(EditorMark(footprint.area_type, footprint.area_key, accent, label=text, started_at=started,
                                      alpha=alpha))
            return stack
        if footprint.kind == "observe":
            rect = agent_marks.inset(safe, 6 * unit)
            draw_guide_frame(dl, rect[:2], (rect[0] + rect[2], rect[1] + rect[3]), radius=8 * unit, unit=unit,
                             inner=True, breath=breath, sweep=sweep, alpha=alpha)
            self._chip(dl, rect, True, chip, unit, safe, alpha)
            snapshot["frames"].append(("replay", rect))
            return stack
        rects = [rect for rect in (agent_marks.clip(self._object_rect(name, unit), safe)
                                   for name in footprint.objects[:8]) if rect is not None]
        if not rects:
            # Nothing to frame in this view: say so where the island's notes appear.
            note = _T("Not in this view: {what}", GUIDE_TCTX).format(what=text)
            size = self._pill_size(note, unit, icon=True)
            rect = agent_marks.banner_rect(size, safe, stack, 8 * unit)
            self._pill(dl, rect, note, kind_color, unit, icon=ACTION_ICONS.get(footprint.kind, ""), alpha=alpha)
            snapshot["chips"].append(note)
            return rect
        extent = guide_frame_extent(unit)
        for rect in rects:
            frame, inner = guide_motion.frame_rect(rect, safe, 3 * unit, extent)
            draw_guide_frame(dl, frame[:2], (frame[0] + frame[2], frame[1] + frame[3]), radius=10 * unit, unit=unit,
                             inner=inner, breath=breath, sweep=sweep, alpha=alpha)
            snapshot["frames"].append(("replay", frame))
        frame, inner = guide_motion.frame_rect(rects[0], safe, 3 * unit, extent)
        self._chip(dl, frame, inner, chip, unit, safe, alpha)
        return stack

    def _draw_view_toast(self, mark: Mark, now: float, unit: float, safe: Rect, stack: Rect | None,
                         snapshot: dict) -> Rect | None:
        info = presence_hooks.restore_info(mark.restore_id)
        if info is None:
            return stack
        actor = self._actor(mark.session_id)[0]
        name = mark.objects[0] if mark.objects else ""
        text = (_T("{actor} moved the view to “{name}”").format(actor=actor or _T("Agent"), name=name) if name
                else _T("{actor} changed the view").format(actor=actor or _T("Agent")))
        buttons = [("view", _T("Restore view"))]
        if info.selection_changed:
            buttons.append(("selection", _T("Restore selection ({count})").format(count=len(info.selected))))
        widths = [scene_button_width(label, unit=unit, label_size=CAPTION.px) for _key, label in buttons]
        controls = sum(widths) + 8 * unit * len(widths) + 44 * unit
        text_width = scene_label_width(text, unit=unit, size=CAPTION.px)
        row = 46 * unit
        two_rows = 14 * unit + text_width + 12 * unit + controls > safe[2]
        size = ((max(28 * unit + text_width, controls + 14 * unit), row * 2 - 6 * unit) if two_rows
                else (14 * unit + text_width + 12 * unit + controls, row))
        rect = agent_marks.banner_rect(size, safe, stack, 8 * unit)
        x, y, w, h = rect
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1, w), max(1, h)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin("##AgentPresenceToast", False, _FLAGS):
                self._publish("scene:agent-presence:toast")
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, (x, y), (x + w, y + h), theme=get_theme(), unit=unit, rounding=12 * unit)
                left = x + 14 * unit
                text_right = x + w - (14 * unit if two_rows else controls)
                scene_label(dl, (left, y), (text_right, y + row - (6 * unit if two_rows else 0)), text, unit=unit,
                            size=CAPTION.px)
                buttons_top = y + h - row + 6 * unit
                cursor = x + w - controls + 6 * unit
                for (key, label), button_width in zip(buttons, widths):
                    imgui.set_cursor_screen_pos((cursor, buttons_top))
                    if scene_button("##AgentRestore:" + key, label, size=(button_width, row - 12 * unit), unit=unit,
                                    kind="tile", label_size=CAPTION.px):
                        self._restore(mark, key)
                    self.control_rects["restore:" + key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                    cursor += button_width + 8 * unit
                imgui.set_cursor_screen_pos((x + w - 40 * unit, buttons_top))
                if scene_button("##AgentRestoreClose", "", symbol="check", size=(34 * unit, row - 12 * unit), unit=unit,
                                kind="tile"):
                    PRESENCE.dismiss(mark.id)
                self.control_rects["restore:close"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            imgui.end()
        finally:
            imgui.pop_style_var()
        snapshot["chips"].append(text)
        return rect

    def _restore(self, mark: Mark, key: str) -> None:
        restore_id = mark.restore_id

        def apply(_context: bpy.types.Context | None) -> None:
            presence_hooks.restore(restore_id, view=key == "view", selection=key == "selection")
        self.app.schedule_action(apply)
        if key == "view":
            PRESENCE.dismiss(mark.id)

    def _draw_control(self, mark: Mark, now: float, unit: float, reduced: bool, display: Rect, safe: Rect,
                      stack: Rect | None, front: imgui.DrawList, back: imgui.DrawList, snapshot: dict) -> Rect | None:
        control = mark.control
        if control is None:
            return stack
        actor, avatar = self._actor(mark.session_id)
        color = agent_marks.action_color("control")
        alpha = agent_marks.mark_alpha(mark.started_at, mark.ended_at, now, linger=_CONTROL_LINGER, reduced=reduced)
        takes_pointer = control.takes_pointer or control.blender
        if takes_pointer and alpha > 0:
            # Blender's own mouse is busy: frame the viewport in the control color.
            rect = agent_marks.inset(display, 3 * unit)
            draw_smooth_rect(back, rect[:2], (rect[0] + rect[2], rect[1] + rect[3]),
                             imgui.get_color_u32(agent_marks.with_alpha(color, alpha)), 8 * unit, 3.5 * unit, target="controls")
            snapshot["frames"].append(("control", rect))
        point = self._control_point(mark)
        if point is not None and alpha > 0:
            draw_guide_pointer(front, point, GuidePointerSpec(color, speaker_texture(avatar) if avatar else 0),
                               font=self.app.font_manager.bold_font, unit=unit, alpha=alpha)
            if mark.ended_at and control.tool in _CLICK_TOOLS:
                draw_guide_ripple(front, point, agent_marks.ripple(mark.ended_at, now, reduced=reduced), unit=unit,
                                  color=color)
            label = render(control_phrase(control), _T)
            size = self._pill_size(label, unit)
            self._pill(front, (point[0] + 26 * unit, point[1] + 14 * unit, *size), label, color, unit, alpha=alpha)
            snapshot["cursor"] = point
        if not mark.running:
            return stack
        counting = mark.countdown_until > now
        name = actor or _T("Agent")
        if counting:
            seconds = max(1, int(mark.countdown_until - now + .999))
            text = _T("{actor} will use the mouse and keyboard in {seconds}s").format(actor=name, seconds=seconds)
        elif takes_pointer:
            text = _T("{actor} is using the mouse and keyboard").format(actor=name)
        else:
            app_name = control.app or _T("an app")
            text = _T("{actor} is operating {app} in the background; your mouse stays yours").format(actor=name, app=app_name)
        hint = _T("Esc stops")
        stop = _T("Stop")
        stop_width = scene_button_width(stop, unit=unit, label_size=CAPTION.px)
        width = (24 * unit + scene_label_width(text, unit=unit, size=CAPTION.px) + 14 * unit
                 + scene_label_width(hint, unit=unit, size=13) + 22 * unit + stop_width + 14 * unit)
        rect = agent_marks.banner_rect((width, 44 * unit), safe, stack, 8 * unit)
        x, y, w, h = rect
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1, w), max(1, h)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin("##AgentControlBanner", False, _FLAGS):
                self._publish("scene:agent-presence:banner")
                dl = imgui.get_window_draw_list()
                draw_smooth_rect_filled(dl, (x, y), (x + w, y + h), imgui.get_color_u32((.165, .09, .035, .96)),
                                        11 * unit, target="surfaces")
                draw_smooth_rect(dl, (x, y), (x + w, y + h), imgui.get_color_u32(color), 11 * unit, 1.5 * unit,
                                 target="controls")
                if counting:
                    fraction = agent_marks.countdown_fraction(mark.countdown_until, now, COUNTDOWN_SECONDS)
                    dl.add_rect_filled((x + 2 * unit, y + h - 4 * unit), (x + 2 * unit + (w - 4 * unit) * fraction, y + h - 2 * unit),
                                       imgui.get_color_u32(color), unit)
                dl.add_circle_filled((x + 14 * unit, y + h * .5), 5 * unit, imgui.get_color_u32(color), 16)
                left = x + 26 * unit
                text_right = x + w - stop_width - 14 * unit - scene_label_width(hint, unit=unit, size=13) - 22 * unit
                scene_label(dl, (left, y), (text_right, y + h), text, unit=unit, size=CAPTION.px, color=(1., .89, .81, 1.))
                hint_left = text_right + 8 * unit
                hint_width = scene_label_width(hint, unit=unit, size=13) + 12 * unit
                draw_smooth_rect_filled(dl, (hint_left, y + 11 * unit), (hint_left + hint_width, y + h - 11 * unit),
                                        imgui.get_color_u32((1., 1., 1., .1)), 6 * unit, target="controls")
                scene_label(dl, (hint_left + 6 * unit, y), (hint_left + hint_width, y + h), hint, unit=unit, size=13,
                            color=_WHITE)
                imgui.set_cursor_screen_pos((x + w - stop_width - 8 * unit, y + 5 * unit))
                if scene_button("##AgentControlStop", stop, size=(stop_width, h - 10 * unit), unit=unit, kind="tile",
                                danger=True, label_size=CAPTION.px):
                    self.stop_control()
                self.control_rects["control:stop"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            imgui.end()
        finally:
            imgui.pop_style_var()
        snapshot["banner"] = text
        return rect

    def _control_point(self, mark: Mark) -> Point | None:
        """The Agent's pointer in this region, when it acts on Blender's own window."""
        control = mark.control
        if control is None or not control.blender or control.window_point is None or control.window_frame is None:
            return None
        try:
            window = self.app.context.window
            region = self.app.context.region
            mapped = agent_marks.window_to_region(control.window_point, control.window_frame,
                                                  (float(window.width), float(window.height)),
                                                  (float(region.x), float(region.y), float(region.width), float(region.height)))
        except (AttributeError, ReferenceError, RuntimeError):
            return None
        if mapped is None:
            return None
        scale = max(float(self.app.screen_scale), 1e-6)
        return mapped[0] / scale, mapped[1] / scale

    # ------------------------------------------------------------------ guides

    def _guide_target(self, step: GuideStep, unit: float, display: Rect, safe: Rect) -> GuideTarget:
        """Resolve a step's target now; a target that cannot be shown says why in ``note``."""
        title = step.title
        if step.kind == "control":
            rect = self._control_rect(step.key)
            return GuideTarget(rect, True, title or _T(CONTROL_NAMES.get(step.key, "Agent panel"), GUIDE_TCTX),
                               note="" if rect is not None else _T("This control is not visible right now.", GUIDE_TCTX))
        if step.kind == "object":
            rect = agent_marks.clip(self._object_rect(step.key, unit), display)
            return GuideTarget(rect, True, title or step.key,
                               note="" if rect is not None else _T("“{name}” is not visible in this view.", GUIDE_TCTX).format(
                                   name=step.key))
        editor = _T(editor_label(step.key))
        if step.key == "VIEW_3D":
            return GuideTarget(agent_marks.inset(safe, 6 * unit), True, title or editor, big=True)
        area = self._other_area(step.key)
        region = self._region_rect(area) if area is not None else None
        if area is None or region is None:
            return GuideTarget(None, False, title or editor,
                               note=_T("{editor} is not in this layout; open it from a workspace tab at the top.", GUIDE_TCTX).format(
                                   editor=editor))
        label = bpy.app.translations.pgettext_iface(step.label) if step.label and step.key == "PROPERTIES" else step.label
        x, y, width, height = region
        tab = None
        tab_open = False
        if step.key == "PROPERTIES" and step.tab:
            try:
                tab_open = area.spaces.active.context == step.tab
            except (AttributeError, ReferenceError, RuntimeError):
                tab_open = False
            reveal = self.reveal
            bar = self._region_rect(area, "NAVIGATION_BAR")
            if bar is not None and reveal.plan is not None and reveal.plan.area_key == area.as_pointer() and reveal.tabs:
                found = tab_rect(reveal.tabs, step.tab, entries=reveal.entries, bar=bar,
                                 scale=bpy.context.preferences.system.ui_scale / max(float(self.app.screen_scale), 1e-6))
                tab = found if found is not None else bar
            elif bar is not None:
                tab = bar
            rest = (x + 16 * unit, y + 46 * unit)
        elif step.key == "OUTLINER" and step.label:
            rest = (x + 40 * unit, y + 30 * unit)
        else:
            rest = (x + width * .5, y + min(40 * unit, height * .3))
        return GuideTarget(region, False, title or label or editor, area.as_pointer(), step.key, tab, rest,
                           tab_open=tab_open)

    def _guide_legs(self, target: GuideTarget, origin: Point, frame: Rect | None, unit: float, reduced: bool,
                    opened: float | None, run: tuple) -> tuple[tuple[guide_motion.Leg, ...], float, tuple[float, ...]]:
        """The pointer's glide, when the frame appears and each arrival (seconds into the step).

        ``opened`` is when the Properties tab opens (switched by the guide, or clicked by the
        user in a hands-on guide); ``None`` while it waits for the user, so the pointer stays on it.
        Every ``run`` of a step glides and lands a little differently, as a hand would.
        """
        if target.rect is None:
            return (), 0., ()
        if target.inside:
            rest = guide_motion.rest_point(frame or target.rect, unit, big=target.big, seed=run)
            if reduced:
                return (guide_motion.Leg(0., 0., rest, rest),), 0., ()
            leg = guide_motion.glide_leg(origin, rest, _GLIDE_START, unit, seed=run)
            arrival = leg.start + leg.duration
            return (leg,), arrival, (arrival,)
        rest = target.rest or (target.rect[0] + target.rect[2] * .5, target.rect[1] + target.rect[3] * .5)
        rest = guide_motion.nudge(rest, (12 * unit, 4 * unit), run)
        tab = (target.tab[0] + target.tab[2] * .5, target.tab[1] + target.tab[3] * .5) if target.tab else None
        if reduced:
            still = tab if tab is not None and opened is None else rest
            return (guide_motion.Leg(0., 0., still, still),), 0., ()
        if tab is not None:
            first = guide_motion.glide_leg(origin, tab, _TAB_GLIDE[0], unit, duration=_TAB_GLIDE[1], seed=run)
            arrival = first.start + first.duration
            if opened is None:
                return (first,), arrival, (arrival,)
            settle = guide_motion.vary(guide_motion.Leg(max(opened + _SETTLE_AFTER_TAB, arrival + .15), _SETTLE_GLIDE,
                                                        tab, rest, 18 * unit), (run, "settle"), unit)
            return (first, settle), settle.start + settle.duration, (arrival,)
        leg = guide_motion.glide_leg(origin, rest, _EDITOR_GLIDE[0], unit, duration=_EDITOR_GLIDE[1], seed=run)
        arrival = leg.start + leg.duration
        return (leg,), arrival, (arrival,)

    def _guide_card_rect(self, target: GuideTarget, size: tuple[float, float], frame: Rect | None, chip: Rect | None,
                         display: Rect, safe: Rect, unit: float, bar: Rect | None) -> Rect:
        """Beside the frame and its chip; for another editor, at the viewport edge where the pointer leaves.

        A demo's caption or stage bar (``bar``) stays readable: the card goes above it when it fits there.
        """
        if target.inside:
            anchor = frame
            if frame is not None and chip is not None:
                left, top = min(frame[0], chip[0]), min(frame[1], chip[1])
                right = max(frame[0] + frame[2], chip[0] + chip[2])
                bottom = max(frame[1] + frame[3], chip[1] + chip[3])
                anchor = (left, top, right - left, bottom - top)
        else:
            goal = target.tab or (target.rest + (1., 1.) if target.rest is not None else target.rect)
            anchor = self._edge_toward(goal, display, unit)
        return agent_marks.coach_rect_clear_of(anchor, size, self._below_header(safe, unit), 24 * unit, bar)

    def _draw_guide(self, guide: Guide, now: float, unit: float, reduced: bool, display: Rect, safe: Rect,
                    dl: imgui.DrawList, snapshot: dict, editors: list[EditorMark]) -> RevealPlan | None:
        step = guide.step
        run = (guide.id, guide.index, guide.run)
        if run != self._run:
            self._run, self._run_started = run, now
        started = self._run_started
        elapsed = now - started
        actor, avatar = self._actor(guide.session_id)
        texture = speaker_texture(avatar) if avatar else 0
        taken = self.demo.takeover_hero(guide.id)
        if taken is not None:
            # A step the user took over from a hero: the card is that hero's.
            actor, texture = taken
        done = guide.index in guide.done
        accent = get_theme().palette.success if done else guidance_colors().focus_edge
        target = self._guide_target(step, unit, display, safe)
        # A hands-on guide waits for the user's click on a Properties tab; elsewhere the guide switches it.
        waiting_tab = guide.hands_on and bool(step.tab) and target.tab is not None
        opened: float | None = _TAB_AT
        if waiting_tab:
            if self._tab_opened is not None and self._tab_opened[0] == run:
                opened = self._tab_opened[1]
            elif target.tab_open:
                self._tab_opened, opened = (run, elapsed), elapsed
            else:
                opened = None
        if (step.check is None and step.kind == "control" and step.key in CLICK_CONTROLS and not done
                and target.rect is not None and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                and agent_marks.contains(target.rect, tuple(imgui.get_mouse_pos()))):
            # Clicking the control is the step.
            PRESENCE.guide_done(guide.id, guide.index)
        extent = guide_frame_extent(unit)
        frame, inner = (None, False)
        if target.rect is not None and target.inside:
            frame, inner = guide_motion.frame_rect(target.rect, display if target.big else safe, 3 * unit, extent)
            inner = inner or target.big
        number = str(guide.index + 1) if len(guide.steps) > 1 else ""
        chip = GuideChipSpec(target.title, number=number, color=accent if done else None, done=done)
        chip_box = None
        if frame is not None:
            chip_font = self.app.font_manager.bold_font
            chip_box = guide_motion.chip_rect(frame, guide_chip_size(chip, chip_font, unit), safe, 8 * unit,
                                              inner=inner or target.big)
        spec = self._guide_card_spec(guide, step, actor, texture, target, opened)
        fonts = GuideCardFonts(self.app.font_manager.bold_font, self.app.font_manager.medium_font)
        width = min(_CARD_WIDTH * unit, safe[2] - 24 * unit)
        card = None
        if width >= 220 * unit:
            # The demo draws after the guide, so its bar is where the last frame put it.
            bar = self.demo.bar_rect if DEMO.current() is not None else None
            card = self._guide_card_rect(target, (width, guide_card_height(spec, width, fonts, unit=unit)), frame,
                                         chip_box, display, safe, unit, bar)
        toward = ((target.rect[0] + target.rect[2] * .5, target.rect[1] + target.rect[3] * .5)
                  if target.rect is not None else (safe[0] + safe[2] * .5, safe[1]))
        origin = guide_motion.edge_point(card, toward, unit) if card is not None else (safe[0] + safe[2] * .5, safe[1])
        legs, frame_at, arrivals = self._guide_legs(target, origin, frame, unit, reduced, opened, run)
        if frame is not None and chip_box is not None and elapsed >= frame_at:
            since = elapsed - frame_at
            draw_guide_frame(dl, frame[:2], (frame[0] + frame[2], frame[1] + frame[3]),
                             radius=(6 if target.big else 10) * unit, unit=unit, inner=inner,
                             color=accent if done else None,
                             breath=guide_motion.breath(since, reduced=reduced),
                             sweep=guide_motion.sweep(since, reduced=reduced))
            draw_guide_chip(dl, chip_box, chip, font=self.app.font_manager.bold_font, unit=unit)
            snapshot["guide_chip"] = chip_box
        pointer = GuidePointerSpec(guidance_colors().focus_edge, texture)
        tip = guide_motion.path_point(legs, elapsed)
        pointer_alpha = 1.
        if tip is not None:
            end = guide_motion.path_end(legs)
            resting = elapsed >= end
            if resting and target.inside:
                pointer_alpha = guide_motion.rest_alpha(elapsed - end, big=target.big)
            if resting and (target.inside or opened is None):
                tip = (tip[0], tip[1] - 3 * unit * guide_motion.float_lift(elapsed - end, reduced=reduced))
            for arrival in arrivals:
                point = guide_motion.path_point(legs, arrival)
                if point is not None:
                    draw_guide_ripple(dl, point, agent_marks.ripple(started + arrival, now, reduced=reduced), unit=unit)
            draw_guide_pointer(dl, tip, pointer, font=self.app.font_manager.bold_font, unit=unit, alpha=pointer_alpha,
                               trail=guide_motion.path_trail(legs, elapsed, unit))
        if not target.inside and target.rect is not None:
            scale = float(self.app.screen_scale)
            window_legs = tuple(replace(leg, origin=self._to_window(leg.origin), target=self._to_window(leg.target),
                                        lift=leg.lift * scale) for leg in legs)
            ripples = tuple((arrival, self._to_window(guide_motion.path_point(legs, arrival))) for arrival in arrivals)
            tab = None
            # The tab keeps its frame until it is open; in a hands-on guide that is the user's click.
            if target.tab is not None and step.tab and (not waiting_tab or opened is None):
                corner = self._to_window(target.tab[:2])
                tab = (corner[0], corner[1], target.tab[2] * scale, target.tab[3] * scale)
            editors.append(EditorMark(target.ui_type, target.area_key, accent, label=target.title, number=number,
                                      started_at=started, frame_at=frame_at, tab=tab, done=done,
                                      pointer=EditorPointer(window_legs, started, guidance_colors().focus_edge,
                                                            texture, ripples=ripples)))
        if card is not None:
            self._draw_guide_card(guide, spec, fonts, card, unit)
        snapshot["guide"] = dict(id=guide.id, index=guide.index, count=len(guide.steps), run=guide.run,
                                 target=target.rect, inside=target.inside, frame=frame, tab=target.tab, card=card,
                                 pointer=tip, title=target.title, note=target.note, ui_type=target.ui_type,
                                 hands_on=guide.hands_on, done=done, opened=opened, helping=guide.helping,
                                 status=spec.status, tone=spec.tone.value)
        if target.area_key and target.ui_type in {"PROPERTIES", "OUTLINER"} and (step.tab or step.label):
            if waiting_tab:
                # Nothing switches; Blender's search lights the row once the user opened the tab.
                label_at = started + opened + _LABEL_AFTER_TAB if opened is not None else math.inf
                return RevealPlan(run, target.area_key, target.ui_type, step.tab, step.label, math.inf, label_at)
            if reduced:
                tab_at, label_at = started + _REDUCED_TAB_AT, started + _REDUCED_LABEL_AT
            else:
                tab_at = started + _TAB_AT
                label_at = started + (_TAB_AT + _LABEL_AFTER_TAB if step.tab else frame_at + .02)
            return RevealPlan(run, target.area_key, target.ui_type, step.tab, step.label, tab_at, label_at)
        return None

    def _guide_status(self, guide: Guide, step: GuideStep, actor: str, target: GuideTarget,
                      opened: float | None) -> tuple[str, GuideCardTone]:
        """What the current step waits for, or that it is being done, done or not done."""
        index = guide.index
        if index in guide.done:
            if index in guide.helped:
                return _T("{actor} did it for you", GUIDE_TCTX).format(actor=actor), GuideCardTone.DONE
            if guide.done_at and guide.done_at - self._run_started < _ALREADY_DONE:
                return _T("Already done", GUIDE_TCTX), GuideCardTone.DONE
            return _T("You did it", GUIDE_TCTX), GuideCardTone.DONE
        if guide.helping == index:
            return _T("{actor} is doing this step…", GUIDE_TCTX).format(actor=actor), GuideCardTone.WORKING
        if guide.missed == index:
            return _T("Not done yet. Try again or do it yourself.", GUIDE_TCTX), GuideCardTone.MISSED
        if guide.hands_on and step.tab and target.tab is not None and opened is None:
            return self._check_status(GuideCheck("tab", value=step.tab)), GuideCardTone.WAITING
        if step.check is not None:
            return self._check_status(step.check), GuideCardTone.WAITING
        if step.kind == "control" and step.key in CLICK_CONTROLS and target.rect is not None:
            return _T("Waiting for you to click it", GUIDE_TCTX), GuideCardTone.WAITING
        return "", GuideCardTone.NONE

    def _check_status(self, check: GuideCheck) -> str:
        cached = self._status_cache
        if cached is None or cached[0] != self._run or cached[1] != check:
            cached = self._status_cache = (self._run, check, check_status(check))
        return cached[2]

    def _guide_card_spec(self, guide: Guide, step: GuideStep, actor: str, texture: int,
                         target: GuideTarget, opened: float | None) -> GuideCardSpec:
        trying = guide.id in self.demo.tries
        taken = guide.id in self.demo.takeovers
        labels = GuideCardLabels(kind=_T("Your turn" if trying or taken else "Showing you", GUIDE_TCTX),
                                 previous=_T("Previous", GUIDE_TCTX), replay=_T("Replay", GUIDE_TCTX),
                                 help=_T("Show this step" if trying else "Do it for me", GUIDE_TCTX),
                                 next=_T("Next", GUIDE_TCTX), done=_T("Done", GUIDE_TCTX),
                                 got_it=_T("Done" if taken else "Got it", GUIDE_TCTX),
                                 collapse=_T("Collapse", GUIDE_TCTX), close=_T("Close", GUIDE_TCTX))
        meta, link = target.note, ""
        reveal = self.reveal
        if (not meta and step.tab and reveal.switched_tab == step.tab and reveal.plan is not None
                and reveal.plan.area_key == target.area_key):
            meta = _T("Switched to the “{tab}” tab", GUIDE_TCTX).format(tab=tab_name(step.tab))
            link = _T("Back to the previous tab", GUIDE_TCTX)
        name = actor or _T("Agent")
        status, tone = self._guide_status(guide, step, name, target, opened)
        # A hands-on guide offers to show any step again; one step at a time.
        offer = (step.offer_help or guide.hands_on) and (guide.helping < 0 or guide.helping == guide.index)
        return GuideCardSpec(name, target.title, step.message, guide.index, len(guide.steps), labels,
                             offer_help=offer, meta=meta, meta_action=link, avatar=texture, status=status, tone=tone)

    def _draw_guide_card(self, guide: Guide, spec: GuideCardSpec, fonts: GuideCardFonts, rect: Rect,
                         unit: float) -> None:
        left, top, width, height = rect
        imgui.set_next_window_pos((left, top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        try:
            # One guide is on screen at a time; its id keeps every window and button identity unique.
            ident = f"##AgentGuide:{guide.id}"
            if imgui.begin(ident, False, _FLAGS):
                self._publish("scene:agent-presence:guide")
                imgui.set_cursor_screen_pos((left, top))
                result = draw_guide_card(f"{ident}:{guide.index}", spec, fonts, (width, height), unit=unit)
                for key, (x, y, w, h) in result.controls.items():
                    self.control_rects["guide:" + key] = ((x, y), (x + w, y + h))
                self._answer_guide(guide, result.action, result.step)
            imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _answer_guide(self, guide: Guide, action: GuideCardAction, step: int) -> None:
        if action is GuideCardAction.PREVIOUS:
            PRESENCE.guide_go(guide.id, guide.index - 1)
        elif action is GuideCardAction.STEP:
            PRESENCE.guide_go(guide.id, step)
        elif action is GuideCardAction.REPLAY:
            PRESENCE.guide_replay(guide.id)
        elif action is GuideCardAction.COLLAPSE:
            PRESENCE.guide_collapse(guide.id)
        elif action is GuideCardAction.CLOSE:
            PRESENCE.finish_guide(guide.id, "closed")
        elif action is GuideCardAction.META:
            self.reveal.back_to_tab()
        elif action is GuideCardAction.NEXT:
            if guide.last:
                PRESENCE.finish_guide(guide.id)
            else:
                PRESENCE.guide_go(guide.id, guide.index + 1)
        elif action is GuideCardAction.HELP:
            self._ask_for_help(guide)

    def _ask_for_help(self, guide: Guide) -> None:
        """Show a try guide's step again, or send the step as the user's next message.

        A step of "Try it yourself" is played by its demo while the guide stays open, and its
        check then completes it. Otherwise a one-step guide is done and a longer one steps aside.
        """
        if guide.id in self.demo.tries:
            if PRESENCE.guide_help(guide.id, guide.index) and not self.demo.show_step(guide.id, guide.index):
                PRESENCE.guide_help_finished(guide.id, guide.index, ok=False)
            return
        if guide.id in self.demo.takeovers:
            # "Do it for me" on a step the user took over hands it back to the hero.
            PRESENCE.finish_guide(guide.id, "closed")
            return
        message = guide.step.message or _T("the step you pointed out")
        if len(guide.steps) > 1:
            request = _T("Please do step {index} for me: {step}", GUIDE_TCTX).format(index=guide.index + 1, step=message)
        else:
            request = _T("Please do this step for me: {step}").format(step=message)
        session_id = guide.session_id
        service = self.app.agent_panel.service
        if len(guide.steps) > 1:
            PRESENCE.guide_collapse(guide.id)
        else:
            PRESENCE.finish_guide(guide.id)

        def send(_context: bpy.types.Context | None) -> None:
            service.queue_message(session_id, request, mode="followup")
        self.app.schedule_action(send)

    def _follow_guide(self, guide: Guide, now: float) -> Guide | None:
        """Read the current step's check, settle a "Do it for me" run that ended, and move on when done."""
        step = guide.step
        if step.check is not None and guide.index not in guide.done and now - self._checked_at >= _CHECK_SECONDS:
            self._checked_at = now
            if check_done(step.check):
                PRESENCE.guide_done(guide.id, guide.index)
        if guide.helping >= 0 and guide.help_ended and now - guide.help_ended >= _HELP_GRACE:
            check = guide.steps[guide.helping].check
            if check is not None and check_done(check):
                PRESENCE.guide_done(guide.id, guide.helping)
            else:
                PRESENCE.guide_help_missed(guide.id, guide.helping)
        PRESENCE.guide_advance(guide.id, now)
        return PRESENCE.guide()

    def _record_ended(self) -> None:
        """Keep what the user did with each hands-on guide that left the screen, for the conversation.

        A guide for a step the user took over from a hero settles that step instead."""
        for end in PRESENCE.take_ended():
            if self.demo.takeover_ended(end):
                continue
            if not end.guide.hands_on or end.reason not in {"done", "closed"}:
                continue
            outcomes = guide_outcomes(end)
            if not outcomes:
                continue
            session_id = end.guide.session_id

            def record(_context: bpy.types.Context | None, session_id: str = session_id,
                       outcomes: list[tuple[str, dict]] = outcomes) -> None:
                for call_id, outcome in outcomes:
                    self.app.agent_panel.service.record_guide_outcome(session_id, call_id, outcome)
            self.app.schedule_action(record)

    def _draw_guide_pill(self, guide: Guide, unit: float, safe: Rect, stack: Rect | None, snapshot: dict) -> Rect | None:
        """A collapsed guide under the island: one click reopens its current step, × ends it."""
        text = _T("Guide {index}/{count}", GUIDE_TCTX).format(index=guide.index + 1, count=len(guide.steps))
        height = 34 * unit
        close = 26 * unit
        # The opener keeps the icon, the words and the arrow; × sits after it.
        opener = 70 * unit + scene_label_width(text, unit=unit, size=CAPTION.px)
        width = opener + close + 6 * unit
        rect = agent_marks.banner_rect((width, height), safe, stack, 8 * unit)
        x, y, w, h = rect
        opener = max(1, w - close - 6 * unit)
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((max(1, w), max(1, h)), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        try:
            if imgui.begin(f"##AgentGuidePill:{guide.id}", False, _FLAGS):
                self._publish("scene:agent-presence:pill")
                dl = imgui.get_window_draw_list()
                imgui.set_cursor_screen_pos((x, y))
                clicked = imgui.invisible_button(f"##AgentGuidePill:{guide.id}:open", (opener, max(1, h)))
                hovered = imgui.is_item_hovered()
                self.control_rects["guide:pill"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
                theme = get_theme()
                draw_smooth_rect_filled(dl, (x, y), (x + w, y + h), imgui.get_color_u32(theme.palette.surface_hovered
                                                                                         if hovered else theme.palette.surface),
                                        10 * unit, target="surfaces")
                draw_smooth_rect(dl, (x, y), (x + w, y + h), imgui.get_color_u32(guidance_colors().focus_edge),
                                 10 * unit, 1.5 * unit, target="surfaces")
                left = x + 10 * unit
                draw_scene_icon(dl, (left, y), (left + 18 * unit, y + h), "material_symbols/pan_tool_alt",
                                (18 * unit, 18 * unit), guidance_colors().focus_edge)
                left += 24 * unit
                imgui.push_font(self.app.font_manager.bold_font, CAPTION.px * unit)
                try:
                    scene_label(dl, (left, y), (x + opener - 30 * unit, y + h), text, unit=unit, size=CAPTION.px)
                finally:
                    imgui.pop_font()
                arrow = x + opener - 18 * unit
                dl.add_polyline(((arrow - 2 * unit, y + h * .5 - 5 * unit), (arrow + 3 * unit, y + h * .5),
                                 (arrow - 2 * unit, y + h * .5 + 5 * unit)), imgui.get_color_u32(theme.palette.text),
                                imgui.DrawFlags.NONE, thickness=1.6 * unit)
                imgui.set_cursor_screen_pos((x + opener, y + (h - close) * .5))
                if control_icon_button(f"##AgentGuidePill:{guide.id}:close", "close", size=close, unit=unit):
                    PRESENCE.finish_guide(guide.id, "closed")
                self.control_rects["guide:pill-close"] = (tuple(imgui.get_item_rect_min()),
                                                          tuple(imgui.get_item_rect_max()))
                if imgui.is_item_hovered():
                    request_item_tooltip(_T("Close", GUIDE_TCTX))
                if clicked:
                    PRESENCE.guide_expand(guide.id)
            imgui.end()
        finally:
            imgui.pop_style_var()
        snapshot["guide"] = dict(id=guide.id, index=guide.index, count=len(guide.steps), collapsed=True, pill=rect)
        return rect

    def _edge_toward(self, rect: Rect | None, display: Rect, unit: float) -> Rect | None:
        if rect is None:
            return None
        x, y, w, h = rect
        dx, dy, dw, dh = display
        center = (x + w * .5, y + h * .5)
        side = 24 * unit
        if center[0] > dx + dw:
            return (dx + dw - side, max(dy, min(center[1], dy + dh - side)) - side * .5, side, side)
        if center[0] < dx:
            return (dx, max(dy, min(center[1], dy + dh - side)) - side * .5, side, side)
        if center[1] > dy + dh:
            return (max(dx, min(center[0], dx + dw - side)) - side * .5, dy + dh - side, side, side)
        return (max(dx, min(center[0], dx + dw - side)) - side * .5, dy, side, side)

    def _publish(self, owner: str) -> None:
        overlays = self.app.__dict__.get("overlay_manager")
        if overlays is not None:
            overlays.register_current_window(level=OverlayLevel.FLOATING, owner=owner)
