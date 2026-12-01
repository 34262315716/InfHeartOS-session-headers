"""Plays the Agents' demos in Studio's viewport, the way people would show the work.

Every hero that demonstrates has a track on the stage (``agent/visibility/demo.py``) and a pointer
of its own, its portrait in a ring of its color: the first hero in the guidance color, the next
ones pink and sky blue. Each step follows its track's clock: the pointer glides to the step's
target (``demo_actions.target``, on the hero's own object) the way a hand would, a little
differently each step (``gui/guide_motion.py``), the key caps and the menu path appear on a side
of it away from the other pointers and the click lands, a drag runs with its value, the action
runs once on Blender's main thread as one undo step (``demo_actions.run``), and the caption bar
names the step. A target in the Properties editor switches its tab when the pointer gets there
and frames the editor.

Pointers move together; a change to the scene waits for the stage (another hero's change, a hero
in edit mode, the moment after a change, the user's go-ahead step by step, the user doing the
step), and a waiting pointer says so under its portrait. One hero gets the caption bar with
pause, replay, speed, finish now and stop; several share the stage bar, one row each. The
portrait (in the bar, a row or on the pointer) opens what the user can do with that hero: pause
only it, do the step themselves (a hands-on guide whose check completes the step; the hero
watches beside it), or write to it. The user's hand in the scene holds everyone; they go on two
seconds after it leaves and look at the scene again. Enter (routed by the app, like Esc) lets a
waiting step go.

Heroes building at once (``agent/visibility/crew.py``) share one stage bar at the top of the scene for
the whole run, one row per hero even while it thinks: what it builds, what it does or waits for
("Waiting for Hertz · 椅子_A") and how many changes it made. A row's menu pauses only that hero or
writes to it while it works, and once it is done undoes its round (``demo_rollback``). A scene
tool's change takes the stage only for the objects it touches, so their changes go together.

When a single demo ends, Watch again undoes its steps and plays it again, and Try it yourself
undoes them and turns the same steps into a hands-on guide whose checks complete each step; its
"Show this step" plays that one step. Both need the demo's steps to still be the newest undo
steps. Drawing never changes Blender data: actions, undo and tab switches run on the host timer.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import sys
from typing import TYPE_CHECKING

import bpy
from bpy_extras.view3d_utils import location_3d_to_region_2d
from mathutils import Vector
from slimgui import imgui

from ..agent.roles.localization import active_locale
from ..agent.speaker_identity import display_speaker_name
from ..agent.tools.guide_tools import TRY_SOURCE
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.tools.blender_scene import journal_hooks
from ..agent.visibility.demo import (ACT, CUE, DEMO, DRAG, END, LINGER, SPEEDS, Demo, DemoStep,
                                     StepResult)
from ..agent.visibility.crew import CREW, CrewMember, CrewState
from ..agent.visibility.journal import JOURNAL
from ..agent.visibility.actions import render as render_phrase, tool_card_phrase
from ..agent.visibility.presence import PRESENCE, GuideEnd, GuideStep
from ..gui import agent_marks, effects_policy, guide_motion, hand_motion
from ..gui.app.style_scopes import push_shell_window
from ..gui.app.themes.guidance import guidance_colors
from ..gui.components.demo_bar import (DemoBarAction, DemoBarFonts, DemoBarLabels, DemoBarSpec, DemoBarState,
                                       demo_bar_size, draw_demo_bar)
from ..gui.components.demo_marks import (CUE_SIDES, cue_corner, cue_side, draw_drag_line, draw_key_caps,
                                         draw_mouse, draw_value_chip, key_caps_size, partial_value)
from ..gui.components.guide_marks import (GuideChipSpec, GuidePointerSpec, draw_guide_chip, draw_guide_pointer,
                                          draw_guide_ripple, guide_chip_size)
from ..gui.components.stage_bar import (StageBarAction, StageBarLabels, StageBarSpec, StageRow, StageRowTone,
                                        draw_stage_bar, stage_bar_size)
from ..gui.scene_surfaces import scene_button, scene_button_width
from ..gui.typography import ACTION
from . import demo_actions, demo_editors, demo_rollback
from .agent_editor_marks import EditorMark, EditorPointer
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...logger import logger

if TYPE_CHECKING:
    from ..gui.app.themes.scheme import Color
    from ..panels.app import AIStudio


Rect = agent_marks.Rect
Point = agent_marks.Point
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)
_RIPPLE = .6
# Blender's own menu words are translated in its operator context.
_MENU_CONTEXTS = ("Operator", "*")
# After the user's hand leaves the scene the heroes wait this long, then look at the scene again.
_YIELD = 2.0
# The pointers of the second to eighth heroes building at once; the first takes the guidance color. Pink and
# sky stay first (the two-hero stage looks as before); the rest are bright on the dark viewport and far apart in
# hue, and every hero's name also shows beside its pointer, so the color is never the only way to tell them.
# The radius (UI units) of the ring the waiting pointers of one thing's parts stand on, around the thing.
_PARKED_RING = 70.
_SLOT_COLORS = ((.957, .447, .714, 1.), (.22, .741, .973, 1.), (.984, .749, .141, 1.), (.204, .827, .600, 1.),
                (.984, .573, .235, 1.), (.655, .545, .980, 1.), (.973, .443, .443, 1.))
_HERO_MENU = "##DemoHeroMenu"


@dataclass(frozen=True)
class _Run:
    """A track's current step for one run: where it points and where its pointer set out from.

    The rest is the hand's plan for the run (1x seconds into it): its strokes toward ``aim`` (the
    goal it planned for; a goal that moves since, as the view turns, pulls the stroke along), when
    it arrives, clicks (``cue``), asks for the stage, acts, drags and ends, and how it backs off
    after the change.
    """

    key: tuple[int, int]
    target: demo_actions.DemoTarget
    start: Point
    tab_switched: bool = False
    legs: tuple[guide_motion.Leg, ...] = ()
    aim: Point | None = None
    begin: float = 0.
    arrive: float = 0.
    cue: float = CUE
    gate: float = ACT
    act: float = ACT
    drag: tuple[float, float] = DRAG
    end: float = END
    back: tuple[guide_motion.Leg, ...] = ()
    feel: hand_motion.HandFeel = hand_motion.STEADY
    # A step in the Properties editor goes there a stage at a time, as the editor changes: "type" when it
    # borrows an editor, then "tab", "content" and "planned"; "none" when no editor can show it, "" for
    # a step in the viewport. ``resume`` is when the next stage may be planned. ``clicks`` are where
    # the hand clicked (the ripples there); ``events`` are the editor changes due at their times, and
    # ``done`` holds the ones that ran. ``prepare`` is a material's New, made once the stage is given.
    stage: str = ""
    area_key: int = 0
    borrowed: bool = False
    resume: float = 0.
    clicks: tuple[tuple[float, Point], ...] = ()
    events: tuple[tuple[float, str, str], ...] = ()
    done: frozenset[int] = frozenset()
    prepare: bool = False
    prepared: bool = False
    tab_rect: Rect | None = None
    # The button the content stage is at, and the one it already turned the wheel for.
    spot: int = 0
    scrolled_for: int = -1
    # A drag whose change follows the hand: begun, and how far the scene was last moved (eased, 0 to 1).
    dragging: bool = False
    dragged: float = -1.


_EDITOR_STAGES = ("type", "tab", "content", "planned")
# A waiting hand glances toward the hero it waits for: every this many seconds, for this long.
_GLANCE = (3.2, .9)
# Blender's axis colors, for an axis-constrained drag's line.
_AXIS_COLORS = {"X": (1., .2, .32, .85), "Y": (.545, .863, 0., .85), "Z": (.157, .565, 1., .85)}
# The action time a step in another editor keeps until its way there is planned.
_UNPLANNED = 1e6
# What a step clicks in the Properties editor after opening its tab.
_SPOT_NAMES = {"material": ("new", "base_color"), "modifier": ("add",)}
# How long the hand lets the editor change before it moves on (1x seconds), and how far apart wheel notches are.
_SETTLE = .3
_NOTCH_SECONDS = .12


def _report(message: str) -> None:
    """The task journal's problems, with the traceback when there is one."""
    if sys.exc_info()[0] is not None:
        logger.exception(message)
    else:
        logger.debug(message)


journal_hooks.report = _report


def blender_label(text: str) -> str:
    """A Blender menu word in the interface language, as its menus show it."""
    translations = bpy.app.translations
    for context in _MENU_CONTEXTS:
        label = translations.pgettext_iface(text, context)
        if label != text:
            return label
    return translations.pgettext_iface(text)


def step_how(step: DemoStep) -> str:
    """How a person does the step: the keys, the menu path and the value, in the interface language."""
    parts = []
    if step.keys:
        parts.append(_T("Press {keys}", GUIDE_TCTX).format(keys=" ".join(step.keys)))
    if step.path:
        parts.append(" › ".join(blender_label(word) for word in step.path))
    if step.action == "select":
        parts.append(_T("Click “{name}”", GUIDE_TCTX).format(name=step.params.get("object", "")))
    elif step.action == "select_faces" and not step.keys:
        parts.append(_T("Click the faces to select them", GUIDE_TCTX))
    elif step.action == "property":
        parts.append(_T("Set it to “{value}”", GUIDE_TCTX).format(value=step.value))
    elif step.value:
        parts.append(step.value)
    return " · ".join(parts)


def step_caption(step: DemoStep) -> str:
    """What a step does, in the user's language: its caption, or the scene tool it stages."""
    if step.caption or step.action != "tool":
        return step.caption
    return render_phrase(tool_card_phrase(str(step.params.get("tool", "")), str(step.params.get("arguments", "")), ""),
                         _T)


def hero_color(slot: int) -> Color:
    """A hero's pointer color by the order it came on stage."""
    if slot <= 0:
        return guidance_colors().focus_edge
    return _SLOT_COLORS[(slot - 1) % len(_SLOT_COLORS)]


class DemoPlayer:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.control_rects: dict[str, tuple[Point, Point]] = {}
        self.debug_snapshot: dict = {}
        # The hero name chips drawn this frame beside crowded pointers (see _draw_track).
        self._name_chips: list[Rect] = []
        # Where the caption or stage bar was drawn last (guide cards keep clear of it).
        self.bar_rect: Rect | None = None
        # Each track's current run and where its pointer is.
        self._runs: dict[int, _Run] = {}
        self._pointers: dict[int, Point] = {}
        # The user's hand in the scene holds everyone; when it left (0 while it is there), and the
        # mouse as the last frame read it (down, over the scene).
        self._held = False
        self._released_at = 0.
        self._hand = (False, False)
        # Guides made by "Try it yourself": guide id -> (session, the demo's steps).
        self.tries: dict[int, tuple[str, tuple[DemoStep, ...]]] = {}
        # Steps the user took over: guide id -> the track whose step it is.
        self.takeovers: dict[int, int] = {}
        # The try guide step a one-step demo is showing: (guide id, step, demo id).
        self._showing: tuple[int, int, int] | None = None
        # Finished demos by their demonstrate call, so the conversation can play or hand them over again.
        self.recent: dict[str, Demo] = {}
        self._busy = False
        self.switched: tuple[str, str] = ("", "")
        # Editors a demo borrowed as Properties and searches it lit (area pointer -> what they showed).
        self._borrowed: dict[int, str] = {}
        self._lit: dict[int, str] = {}
        # Drags whose change follows the hand (demo id, run), and whether motion is reduced.
        self._drags: set[tuple[int, int]] = set()
        # The task journal: what each run's change will touch, kept before it starts (snapshot, names, the
        # scene's object names then).
        self._before: dict[tuple[int, int], tuple[str, tuple[str, ...], frozenset[str]]] = {}
        self._reduced = False
        # The hero menu: the track it is for (or a hero building at once: its conversation and actor), and what
        # the user is writing to that hero.
        self._menu = 0
        self._crew_menu: tuple[str, str] = ("", "")
        self._saying = False
        self._say_text = ""
        self._open_menu = False
        self._close_menu = False
        # The objects each scene tool's run touches, read from the scene once per run.
        self._claimed: dict[tuple[int, int], frozenset[str]] = {}

    # ------------------------------------------------------------------ host

    def _override(self) -> dict:
        context = self.app.context
        return {"window": context.window, "area": context.area, "region": context.region}

    def _properties_area(self) -> bpy.types.Area | None:
        try:
            host, window = self.app.context.area, self.app.context.window
            return next((area for area in window.screen.areas if area.type == "PROPERTIES" and area != host), None)
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _region_rect(self, area: bpy.types.Area) -> Rect | None:
        try:
            region = next((item for item in area.regions if item.type == "WINDOW" and item.width > 1), None)
            if region is None:
                return None
            host = self.app.context.region
            scale = max(float(self.app.screen_scale), 1e-6)
            return ((region.x - host.x) / scale, (host.y + host.height - (region.y + region.height)) / scale,
                    region.width / scale, region.height / scale)
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _screen(self, point: tuple[float, float, float] | None, fallback: Point) -> Point:
        if point is None:
            return fallback
        try:
            context = self.app.context
            found = location_3d_to_region_2d(context.region, context.region_data, Vector(point))
        except (AttributeError, ReferenceError, RuntimeError, ValueError):
            return fallback
        return tuple(self.app.region_to_imgui_position(tuple(found))) if found is not None else fallback

    def _schedule(self, callback) -> None:
        def run() -> None:
            try:
                callback()
            except Exception:
                logger.exception("A demo callback failed")
            return None
        bpy.app.timers.register(run, first_interval=0.0)

    # ------------------------------------------------------------------ who

    def _hero_name(self, demo: Demo) -> str:
        if demo.speaker.get("name"):
            return display_speaker_name(demo.speaker, active_locale())
        island = self.app.__dict__.get("activity_island")
        name = island.actor_for(demo.session_id)[0] if island is not None and demo.session_id else ""
        return name or _T("Agent")

    def _avatar(self, demo: Demo, fallback: int) -> int:
        """The hero's portrait: its own, else the conversation's hero, else the Agent's."""
        avatar = demo.speaker.get("avatar")
        if isinstance(avatar, str) and avatar:
            return speaker_texture(avatar)
        return fallback or speaker_texture("")

    @property
    def menu_open(self) -> bool:
        """The hero menu (a popup) is open: the demo keeps drawing under it."""
        return bool(self._menu or self._crew_menu[1])

    def close_menu(self) -> bool:
        """Esc with the hero menu open closes the menu (the next Esc stops the demo)."""
        if not self.menu_open:
            return False
        self._close_menu = True
        return True

    def _claims(self, demo: Demo) -> frozenset[str]:
        """The objects a scene tool's change touches: the names it gives that the scene or a hero's territory
        holds (none for a demonstrated step, which takes the whole stage)."""
        if demo.step.action != "tool":
            return frozenset()
        key = (demo.id, demo.run)
        claimed = self._claimed.get(key)
        if claimed is None:
            names = [name for name in demo.step.params.get("objects", ()) if isinstance(name, str)]
            claimed = frozenset({name for name in names if name in bpy.data.objects}
                                | CREW.claims(demo.session_id, names))
            self._claimed[key] = claimed
        return claimed

    # ------------------------------------------------------------------ clock

    def _advance(self, demo: Demo) -> None:
        """Ask for the stage when the step's change is near, run its action at its time and move on after it
        reported; once per run."""
        if demo.status != "playing" or demo.paused or demo.held:
            return
        elapsed = demo.elapsed(DEMO.now())
        if demo.results[demo.index] is None and not demo.acting:
            if demo.gated != demo.run:
                # The hand's plan says when the change is near; without one yet (the run's first
                # frame) nothing is due, except for a rush, which runs at once.
                run = self._runs.get(demo.id)
                planned = run is not None and run.key == (demo.id, demo.run)
                if (elapsed >= run.gate if planned else demo.rush):
                    DEMO.gate(demo.id, demo.run, self._claims(demo))
                return
            run = self._runs.get(demo.id)
            key = (demo.id, demo.run)
            if run is not None and run.key == key and run.prepare and not run.prepared:
                # The stage is given at the New click: the material appears before the Base Color click.
                self._runs[demo.id] = replace(run, prepared=True)
                step, focus, session_id = demo.step, demo.focus, demo.session_id

                def prepare() -> None:
                    self._keep_before(session_id, step, focus, key)
                    demo_actions.prepare(step, focus)
                self._schedule(prepare)
            if (run is not None and run.key == key and demo.step.drag and demo.step.action in demo_actions.PROGRESSIVE
                    and not self._reduced and not demo.rush):
                self._follow_drag(demo, run, elapsed)
            if elapsed < demo.act_at:
                return
            claimed = DEMO.claim_action(demo.id, demo.run, self._claims(demo))
            if claimed is None:
                return
            if claimed.action == "tool":
                # A scene tool on stage runs from its call once it sees the claim, and reports its result.
                return
            demo_id, run, override, focus = demo.id, demo.run, self._override(), demo.focus
            first = demo.index == 0 and not any(result is not None for result in demo.results)
            current = self._runs.get(demo.id)
            target = current.target if current is not None and current.key == key else demo_actions.DemoTarget()
            session_id, actor, speaker = demo.session_id, demo.actor, dict(demo.speaker)

            def act() -> None:
                if first:
                    demo_actions.mark_start(override, _T("Before the demo", GUIDE_TCTX))
                self._keep_before(session_id, claimed, focus, (demo_id, run))
                result = demo_actions.run(claimed, override, focus, key=(demo_id, run))
                self._drags.discard((demo_id, run))
                DEMO.report(demo_id, run, result, edit=demo_actions.in_edit_mode())
                if result.ok:
                    self._journal_step(session_id, "demo", claimed.caption, claimed, (demo_id, run), result.objects,
                                       target, actor=actor, speaker=speaker)
            self._schedule(act)
        elif demo.results[demo.index] is not None and elapsed >= demo.end_at:
            DEMO.advance(demo.id, demo.run)

    def _follow_drag(self, demo: Demo, run: _Run, elapsed: float) -> None:
        """The drag's change follows the hand: it begins once the step has the stage and moves the scene as
        far as the hand got, eased the way the hand moves; the step's action finishes it."""
        key = run.key
        if not run.dragging:
            self._runs[demo.id] = run = replace(run, dragging=True)
            self._drags.add(key)
            step, focus, override, session_id = demo.step, demo.focus, self._override(), demo.session_id

            def begin() -> None:
                self._keep_before(session_id, step, focus, key)
                demo_actions.begin_drag(step, override, focus, key)
            self._schedule(begin)
        first, last = run.drag
        progress = max(0., min(1., (elapsed - first) / max(last - first, 1e-3)))
        eased = guide_motion.minimum_jerk(guide_motion.skew(progress, .42))
        if abs(eased - run.dragged) > 1e-4:
            self._runs[demo.id] = replace(run, dragged=eased)
            self._schedule(lambda: demo_actions.drag_to(key, eased))

    # ------------------------------------------------------------------ the task journal

    def _keep_before(self, session_id: str, step: DemoStep, focus: str, key: tuple[int, int]) -> None:
        """Main thread, before a run's change starts: keep what it will touch as it is (once per run)."""
        if key in self._before:
            return
        path, kept = journal_hooks.capture_before(session_id, demo_actions.step_objects(step, focus))
        self._before[key] = (path, kept, journal_hooks.scene_names())

    def _journal_step(self, session_id: str, kind: str, caption: str, step: DemoStep, key: tuple[int, int],
                      objects: tuple[str, ...], target: demo_actions.DemoTarget, *, actor: str = "",
                      speaker: dict | None = None) -> None:
        """Main thread, after a run's change: journal it with what it changed and made."""
        before, kept, known = self._before.pop(key, ("", (), frozenset()))
        created = tuple(sorted(journal_hooks.scene_names() - known)) if known else ()
        changed = tuple(name for name in dict.fromkeys(objects) if name not in created)
        journal_hooks.record_step(session_id, kind, caption, actor=actor, speaker=speaker, objects=changed,
                                  created=created, before=before, before_objects=kept, target=target.point,
                                  end=target.end, pivot=target.pivot, action=step.action, keys=step.keys,
                                  path=step.path, value=step.value, drag=step.drag)

    @staticmethod
    def _replayable(demo: Demo) -> bool:
        """The conversation's latest task holds changes to replay."""
        return any(step.kind != "user" for step in JOURNAL.steps(demo.session_id))

    def _journal_user(self, demo: Demo, text: str) -> None:
        """What the user did on the stage, for the replay's "you" row."""
        JOURNAL.record(demo.session_id, "user", text, speaker=dict(demo.speaker))

    def _drop_drags(self, tracks: tuple[Demo, ...]) -> None:
        """A drag whose run ended without its action (stopped, replayed) puts the scene back."""
        current = {(demo.id, demo.run) for demo in tracks if demo.status == "playing"}
        stale = [key for key in self._drags if key not in current]
        if not stale:
            return
        override = self._override()
        for key in stale:
            self._drags.discard(key)
            self._schedule(lambda key=key: demo_actions.drop_drag(key, override))

    def _hold(self, tracks: tuple[Demo, ...], now: float) -> None:
        """The user's hand in the scene (a press outside Studio's windows) holds every hero; they go on
        two seconds after it leaves and look at the scene again."""
        # A press on the scene belongs to Blender: Studio's pointer router knows it, ImGui never sees it.
        down = self.app.scene_pointer_down()
        playing = [demo for demo in tracks if demo.status == "playing"]
        self._hand = (down, bool(playing))
        if down and playing:
            # Every hero playing now waits, also one that started while the hand was already there.
            self._held, self._released_at = True, 0.
            if any(not demo.held for demo in playing):
                DEMO.hold_all(True)
        elif self._held and not down:
            if not self._released_at:
                self._released_at = now
            elif now - self._released_at >= _YIELD:
                self._held = False
                self._released_at = 0.
                DEMO.hold_all(False)
                # Look again: every step in the scene aims at it as the user left it.
                self._runs = {key: run for key, run in self._runs.items() if run.stage in _EDITOR_STAGES}

    # ------------------------------------------------------------------ drawing

    def draw(self, now: float, unit: float, reduced: bool, safe: Rect, dl: imgui.DrawList, avatar: int,
             editors: list[EditorMark], avoid: tuple[Rect, ...] = (), top: float | None = None) -> bool:
        """Draw every hero's demo; return whether one is on screen.

        ``avoid`` holds what a hero stepping aside keeps clear of besides the bar (the guide card). Heroes
        building at once share a stage bar at ``top`` (under Studio's header).
        """
        self.control_rects = {}
        bar, self.bar_rect = self.bar_rect, None
        tracks = DEMO.tracks()
        self._settle_shown()
        for demo in tracks:
            if demo.status != "playing" and demo.ended_at and (
                    (demo.single and demo.status == "finished" and now - demo.ended_at > 1.2)
                    or (demo.status == "stopped" and now - demo.ended_at > LINGER)):
                # A shown step and a stopped demo leave by themselves; a finished demo waits for an answer.
                DEMO.close(demo.id)
        self._reduced = reduced
        DEMO.touch()
        tracks = DEMO.tracks()
        self._drop_drags(tracks)
        crew = CREW.current()
        # Name chips drawn this frame: one placed where another already is moves down below it. Every frame starts
        # empty (a crew that only thinks returns early below, and its chips once piled up frame after frame).
        self._name_chips = []
        if not tracks:
            self.restore_editors()
            self._runs.clear()
            self._pointers.clear()
            self._claimed.clear()
            self._held, self._released_at, self._menu = False, 0., 0
            if crew is None:
                self._crew_menu = ("", "")
                self.debug_snapshot = {}
                return False
            # Every hero building at once thinks: the stage bar stays, one row each, and each pointer waits
            # where its hero builds.
            self._draw_parked(crew, (), now, unit, reduced, safe, dl, avatar)
            self._draw_crew(crew, (), unit, safe, avatar, top)
            self._draw_crew_menu(unit)
            self.debug_snapshot = dict(tracks=[], crew=self._crew_snapshot(crew), bar=self.bar_rect, menu=0)
            return True
        for stale in [key for key in self._runs if DEMO.get(key) is None]:
            self._runs.pop(stale, None)
            self._pointers.pop(stale, None)
        for stale in [key for key in self._claimed if DEMO.get(key[0]) is None]:
            self._claimed.pop(stale, None)
        self._hold(tracks, now)
        self._settle_editors(tracks)
        for demo in tracks:
            if demo.status == "playing" and demo.user_run == demo.run and not demo.guide_id:
                # A step the user takes over shows them how, as a hands-on guide.
                self._show_takeover(demo)
            self._advance(demo)
            if demo.status == "finished" and demo.source and not demo.single:
                self._remember(DEMO.get(demo.id) or demo)
        tracks = DEMO.tracks()
        positions = dict(self._pointers)
        avoid = (*avoid, bar) if bar is not None else avoid
        snapshots = [self._draw_track(demo, now, unit, reduced, safe, dl, avatar, editors, positions, avoid)
                     for demo in tracks]
        if crew is not None:
            self._draw_parked(crew, tracks, now, unit, reduced, safe, dl, avatar)
            self._draw_crew(crew, tracks, unit, safe, avatar, top)
        elif len(tracks) == 1:
            self._draw_bar(tracks[0], unit, safe, self._avatar(tracks[0], avatar))
        else:
            self._draw_stage(tracks, unit, safe, avatar)
        self._draw_hits(tracks, unit, avatar)
        self._draw_hero_menu(unit)
        self._draw_crew_menu(unit)
        self.debug_snapshot = dict(snapshots[-1], crew=self._crew_snapshot(crew) if crew is not None else None,
                                   tracks=[
            dict(id=demo.id, actor=demo.actor, slot=demo.slot, index=demo.index, status=demo.status,
                 waiting=demo.waiting, waiting_for=demo.waiting_for, paused=demo.paused, held=demo.held,
                 user=demo.user_run == demo.run, results=[None if result is None else
                                                          ("user" if result.by_user else result.ok)
                                                          for result in demo.results],
                 pointer=self._pointers.get(demo.id), name=self._hero_name(demo))
            for demo in tracks], held=self._held, hand=self._hand, edit_owner=DEMO.edit_owner, menu=self._menu,
            bar=self.bar_rect)
        return True

    @staticmethod
    def _crew_snapshot(crew: CrewState) -> dict:
        return dict(session=crew.session_id, working=crew.working, taking_turns=crew.taking_turns,
                    members=[dict(actor=member.actor, label=member.label, status=member.status,
                                  changes=member.changes, paused=member.paused) for member in crew.members])

    def _waiting_text(self, demo: Demo) -> str:
        """What a hero waits for, under its portrait ("" when it does not)."""
        if demo.status != "playing":
            return ""
        if demo.user_run == demo.run:
            return _T("Watching you", GUIDE_TCTX)
        if demo.paused:
            return _T("Paused by you", GUIDE_TCTX)
        if demo.held:
            return _T("Waiting for your hand", GUIDE_TCTX)
        other = DEMO.get(demo.waiting_for) if demo.waiting_for else None
        name = self._hero_name(other) if other is not None else ""
        if demo.waiting == "approve":
            return _T("Waiting for you · Enter", GUIDE_TCTX)
        if demo.waiting == "mode" and other is not None:
            if other.paused:
                return _T("Waiting for {name} · paused by you", GUIDE_TCTX).format(name=name)
            return _T("Waiting for {name} · edit mode", GUIDE_TCTX).format(name=name)
        if demo.waiting == "busy" and other is not None:
            if demo.waiting_on:
                return _T("Waiting for {name} · {object}", GUIDE_TCTX).format(name=name, object=demo.waiting_on)
            return _T("Waiting for {name}", GUIDE_TCTX).format(name=name)
        return ""

    # ------------------------------------------------------------------ the hand

    @staticmethod
    def _target_size(step: DemoStep, target: demo_actions.DemoTarget) -> float:
        """How big the step's target is to the hand, in design pixels: a small one takes aiming."""
        if target.tab:
            return 16.
        if step.drag:
            return 22.
        if step.action == "view" or target.point is None:
            return 80.
        return 34. if step.action == "select_faces" else 40.

    def _pivot(self, target: demo_actions.DemoTarget) -> Point | None:
        """Where a rotation turns around, on screen."""
        if target.pivot is None:
            return None
        middle = (-1e9, -1e9)
        point = self._screen(target.pivot, middle)
        return None if point == middle else point

    def _plan(self, demo: Demo, run: _Run, goal: Point, end: Point | None, elapsed: float, unit: float,
              reduced: bool, others: tuple[Point, ...]) -> _Run:
        """The hand's plan for this run, made once and told to the stage: its strokes to the goal, when
        it clicks, asks for the stage, acts and ends, and how it backs off after the change."""
        step, key = demo.step, run.key
        # A run planned again mid-step (the user's hand left the scene) goes on from where it is.
        begin = elapsed if elapsed > .05 else 0.
        if reduced:
            legs, arrive, cue = (), begin, max(CUE, begin)
        else:
            think = guide_motion.seeded(key, "think").uniform(.04, .18) if not begin else 0.
            move = hand_motion.plan_move(run.start, goal, run.feel, key, start=begin + think,
                                         size=self._target_size(step, run.target), unit=unit, avoid=others)
            legs, arrive, cue = move.legs, move.arrive, move.ready
        if step.drag:
            drag = (cue + DRAG[0] - CUE, cue + DRAG[1] - CUE)
            gate, act = drag
        else:
            drag = DRAG
            gate = act = cue + ACT - CUE
        finish = act + END - ACT
        back: tuple[guide_motion.Leg, ...] = ()
        if not reduced:
            final = end if end is not None and step.drag else goal
            came = (final[0] + 1., final[1] - 1.) if step.drag else run.start
            back = (hand_motion.step_back(final, came, run.feel, act + .25, unit),)
        DEMO.set_beats(demo.id, demo.run, act, finish)
        return replace(run, legs=legs, aim=goal, begin=begin, arrive=arrive, cue=cue, gate=gate, act=act,
                       drag=drag, end=finish, back=back)

    def _hand_point(self, run: _Run, goal: Point, elapsed: float, now: float, unit: float,
              reduced: bool) -> tuple[Point, tuple[guide_motion.Leg, ...]]:
        """Where the hand is and the strokes it follows: the plan, pulled along to where the goal is now
        (the view may have turned), and a slow drift while it rests."""
        legs = run.legs + run.back
        point = guide_motion.path_point(legs, elapsed)
        if point is None:
            point = goal
        else:
            aim = run.aim or goal
            pull = max(0., min(1., (elapsed - run.begin) / max(run.arrive - run.begin, 1e-3)))
            point = (point[0] + (goal[0] - aim[0]) * pull, point[1] + (goal[1] - aim[1]) * pull)
        if not reduced and not guide_motion.moving(legs, elapsed):
            dx, dy = hand_motion.drift(run.feel, now, run.key, unit)
            point = (point[0] + dx, point[1] + dy)
        return point, legs

    def _draw_axis(self, dl: imgui.DrawList, step: DemoStep, target: demo_actions.DemoTarget, safe: Rect,
                   unit: float) -> None:
        """Blender's line for an axis-constrained drag (G X, R Z): through the pivot, in the axis color."""
        axis = step.keys[1] if len(step.keys) > 1 else ""
        pivot = target.pivot if target.pivot is not None else target.point
        if axis not in _AXIS_COLORS or pivot is None:
            return
        direction = tuple(1. if name == axis else 0. for name in "XYZ")
        reach = 1e3
        ends: list[Point] = []
        for sign in (-1., 1.):
            for _attempt in range(6):
                far = tuple(value + sign * reach * part for value, part in zip(pivot, direction))
                outside = (-1e9, -1e9)
                point = self._screen(far, outside)
                if point != outside:
                    ends.append(point)
                    break
                reach *= .2
        if len(ends) < 2:
            return
        dl.push_clip_rect((safe[0], safe[1]), (safe[0] + safe[2], safe[1] + safe[3]), True)
        try:
            dl.add_line(ends[0], ends[1], imgui.get_color_u32(_AXIS_COLORS[axis]), 1.6 * unit)
        finally:
            dl.pop_clip_rect()

    # ------------------------------------------------------------------ into other editors

    def _to_window(self, point: Point) -> Point:
        """A point of Studio's viewport in window pixels (top-left origin)."""
        try:
            host, window = self.app.context.region, self.app.context.window
            scale = float(self.app.screen_scale)
            return host.x + point[0] * scale, window.height - host.y - host.height + point[1] * scale
        except (AttributeError, ReferenceError, RuntimeError):
            return point

    def _from_window(self, point: Point) -> Point:
        """A window point (top-left origin) in Studio's viewport coordinates."""
        try:
            host, window = self.app.context.region, self.app.context.window
            scale = max(float(self.app.screen_scale), 1e-6)
            return (point[0] - host.x) / scale, (point[1] - (window.height - host.y - host.height)) / scale
        except (AttributeError, ReferenceError, RuntimeError):
            return point

    def _window_leg(self, leg: guide_motion.Leg) -> guide_motion.Leg:
        bezier = None if leg.bezier is None else (self._to_window(leg.bezier[0]), self._to_window(leg.bezier[1]))
        return replace(leg, origin=self._to_window(leg.origin), target=self._to_window(leg.target), bezier=bezier,
                       lift=leg.lift * float(self.app.screen_scale))

    def _area(self, key: int) -> bpy.types.Area | None:
        try:
            return next((area for area in self.app.context.window.screen.areas if area.as_pointer() == key), None)
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _reach(self, run: _Run, point: Point, at: float, unit: float, reduced: bool, others: tuple[Point, ...],
               size: float) -> tuple[_Run, float]:
        """The hand's next move: to ``point`` from where its last move ended, starting no earlier than ``at``.
        Returns the run with the move added and the time the hand clicks there."""
        origin = run.legs[-1].target if run.legs else run.start
        begin = max(at, guide_motion.path_end(run.legs))
        if reduced:
            return replace(run, legs=run.legs + (guide_motion.Leg(begin, 0., origin, point),), aim=point,
                           arrive=begin), begin + .3
        move = hand_motion.plan_move(origin, point, run.feel, (run.key, len(run.legs)), start=begin, size=size,
                                     unit=unit, avoid=others)
        legs = run.legs + (move.legs or (guide_motion.Leg(begin, 0., origin, point),))
        return replace(run, legs=legs, aim=point, arrive=move.arrive), move.ready

    def _editor_run(self, demo: Demo, run: _Run, elapsed: float, unit: float, reduced: bool,
                    others: tuple[Point, ...]) -> _Run:
        """A Properties step's way there, planned a stage at a time as the editor changes, and the editor
        changes that are due. The stages: borrow an editor when the layout has none, open the tab, then click
        the buttons."""
        run = self._editor_events(run, elapsed)
        if run.stage in ("planned", "none") or elapsed < run.resume:
            return run
        try:
            window, host = self.app.context.window, self.app.context.area
        except (AttributeError, ReferenceError, RuntimeError):
            return replace(run, stage="none")
        if not run.stage:
            area = demo_editors.properties_area(window, host)
            borrowed = area is None
            if borrowed:
                area = demo_editors.borrow_area(window, host)
            if area is None:
                return replace(run, stage="none")
            think = 0. if reduced else guide_motion.seeded(run.key, "think").uniform(.04, .18)
            # Nothing acts before the way is planned (a material's New may take the stage before that).
            DEMO.set_beats(demo.id, demo.run, _UNPLANNED, _UNPLANNED + END - ACT)
            run = replace(run, stage="type" if borrowed else "tab", area_key=area.as_pointer(), borrowed=borrowed,
                          begin=elapsed, resume=elapsed + think, gate=_UNPLANNED, act=_UNPLANNED)
            if elapsed < run.resume:
                return run
        area = self._area(run.area_key)
        if area is None:
            return self._no_editor(run)
        step, tab = demo.step, run.target.tab
        if run.stage == "type":
            point = demo_editors.type_button(area, window)
            if point is None:
                return self._no_editor(run)
            run, click = self._reach(run, self._from_window(point), elapsed, unit, reduced, others, 16.)
            return replace(run, stage="tab", resume=click + _SETTLE, cue=click, clicks=run.clicks + ((click, run.aim),),
                           events=run.events + ((click, "switch", "PROPERTIES"),))
        if run.stage == "tab":
            if area.type != "PROPERTIES":
                return replace(run, resume=elapsed + .05)
            found = demo_editors.tab_spot(area, window, tab)
            events: tuple[tuple[float, str, str], ...] = ()
            at = elapsed
            if found is None:
                # An unknown bar: the hand points near its top and the tab opens all the same.
                point, rect = demo_editors.tab_point(area, window, tab), demo_editors.tab_rect_in(area, window, tab)
            else:
                spot, rect = found
                point = spot.point
                if spot.notches:
                    # A short bar: the hand turns the wheel over it until the tab shows.
                    bar = demo_editors.region(area, "NAVIGATION_BAR")
                    if bar is not None:
                        x, y, width, height = demo_editors.window_rect(bar, window)
                        run, hover = self._reach(run, self._from_window((x + width * .5, y + height * .5)), at, unit,
                                                 reduced, others, 24.)
                        events += tuple((hover + _NOTCH_SECONDS * notch, "scroll_bar",
                                         "1" if spot.notches > 0 else "-1") for notch in range(abs(spot.notches)))
                        at = hover + _NOTCH_SECONDS * abs(spot.notches) + .1
            if point is None:
                return self._no_editor(run)
            run, click = self._reach(run, self._from_window(point), at, unit, reduced, others, 16.)
            events += ((click, "tab", tab),)
            if step.action == "property" and run.target.label:
                events += ((click + .2, "light", blender_label(run.target.label)),)
            return replace(run, stage="content", resume=click + _SETTLE, cue=run.cue if run.clicks else click,
                           clicks=run.clicks + ((click, run.aim),), events=run.events + events, tab_rect=rect)
        # The buttons, one at a time: once the tab is open their places are known. A button out of sight
        # takes the wheel first; its place is read again once the editor scrolled.
        try:
            opened = area.spaces.active.context == tab
        except (AttributeError, ReferenceError, RuntimeError):
            opened = False
        if not opened:
            return replace(run, resume=elapsed + .05)
        names = _SPOT_NAMES.get(step.action, ("row",))
        name = names[min(run.spot, len(names) - 1)]
        spot = demo_editors.content_spot(area, window, tab, name)
        if spot is None:
            return self._no_editor(run)
        main = demo_editors.region(area)
        if spot.notches and run.scrolled_for != run.spot and main is not None:
            x, y, width, height = demo_editors.window_rect(main, window)
            run, hover = self._reach(run, self._from_window((x + width * .55, y + height * .5)), elapsed, unit, reduced,
                                     others, 120.)
            notches = tuple((hover + _NOTCH_SECONDS * notch, "scroll", "1" if spot.notches > 0 else "-1")
                            for notch in range(abs(spot.notches)))
            return replace(run, events=run.events + notches, scrolled_for=run.spot,
                           resume=hover + _NOTCH_SECONDS * abs(spot.notches) + .15)
        # Once the wheel turned, the button is where the editor shows it now (Blender stops at the content's end).
        point = spot.here if run.scrolled_for == run.spot else spot.point
        run, click = self._reach(run, self._from_window(point), elapsed, unit, reduced, others,
                                 18. if name == "base_color" else 24.)
        run = replace(run, clicks=run.clicks + ((click, run.aim),))
        if name == "new":
            # New makes the material when it is clicked: the change takes the stage there, and Base Color is lit.
            return replace(run, gate=click, prepare=True, spot=run.spot + 1, resume=click + .45,
                           events=run.events + ((click + .2, "light", blender_label("Base Color")),))
        if run.spot + 1 < len(names):
            return replace(run, spot=run.spot + 1, resume=click + .2)
        finish = click + END - ACT
        came = run.legs[-1].origin if run.legs else run.start
        back = () if reduced else (hand_motion.step_back(run.aim, came, run.feel, click + .25, unit),)
        DEMO.set_beats(demo.id, demo.run, click, finish)
        return replace(run, stage="planned", gate=click if run.gate >= _UNPLANNED else run.gate, act=click,
                       end=finish, back=back)

    def _no_editor(self, run: _Run) -> _Run:
        """No editor shows the step after all: the hand points from the viewport's edge, planned afresh."""
        start = self._pointers.get(run.key[0], run.start)
        return replace(run, stage="none", aim=None, legs=(), start=start)

    def _editor_events(self, run: _Run, elapsed: float) -> _Run:
        """Run the editor changes that are due, each once, on the host timer."""
        due = [index for index, (at, _kind, _value) in enumerate(run.events) if at <= elapsed and index not in run.done]
        for index in due:
            _at, kind, value = run.events[index]
            self._schedule(lambda key=run.area_key, kind=kind, value=value: self._editor_change(key, kind, value))
        return replace(run, done=run.done | frozenset(due)) if due else run

    def _editor_change(self, key: int, kind: str, value: str) -> None:
        area = self._area(key)
        if area is None:
            return
        if kind == "switch":
            previous = demo_editors.switch(area, value)
            if previous and previous != value:
                self._borrowed.setdefault(key, previous)
        elif kind == "tab":
            self.switched = (value, demo_editors.open_tab(area, value))
        elif kind == "light":
            previous = demo_editors.light(area, value)
            if previous is not None:
                self._lit.setdefault(key, previous)
        elif kind in {"scroll", "scroll_bar"}:
            demo_editors.scroll(area, self.app.context.window, int(value),
                                "NAVIGATION_BAR" if kind == "scroll_bar" else "WINDOW")

    def _settle_editors(self, tracks: tuple[Demo, ...]) -> None:
        """Put back what demos changed in editors: a search once no current step needs it, every borrowed
        editor once no hero plays."""
        playing = {demo.id: demo for demo in tracks if demo.status == "playing"}
        current = {run.area_key for demo_id, run in self._runs.items()
                   if run.area_key and demo_id in playing and run.key == (demo_id, playing[demo_id].run)}
        freed = {key: self._lit.pop(key) for key in [key for key in self._lit if key not in current]}
        if freed:
            def put_back() -> None:
                for key, previous in freed.items():
                    area = self._area(key)
                    if area is not None:
                        demo_editors.light(area, previous)
            self._schedule(put_back)
        if self._borrowed and not playing:
            self.restore_editors()

    def restore_editors(self, *, now: bool = False) -> None:
        """Every editor a demo changed shows what it showed before: on the host timer, or ``now`` (closing)."""
        borrowed, self._borrowed = dict(self._borrowed), {}
        lit, self._lit = dict(self._lit), {}
        if not borrowed and not lit:
            return

        def put_back() -> None:
            for key, previous in lit.items():
                area = self._area(key)
                if area is not None:
                    demo_editors.light(area, previous)
            for key, previous in borrowed.items():
                area = self._area(key)
                if area is not None:
                    demo_editors.switch(area, previous)
        if now:
            put_back()
        else:
            self._schedule(put_back)

    def _editor_mark(self, demo: Demo, run: _Run, elapsed: float, color: Color, texture: int,
                     editors: list[EditorMark]) -> None:
        """The editor the hand works in: its frame from the first click, the tab, and the hand there."""
        area = self._area(run.area_key)
        if area is None or run.stage in ("", "none"):
            return
        step = demo.step
        label = " › ".join(blender_label(word) for word in step.path) or step_caption(step)
        if run.borrowed and area.type != "PROPERTIES":
            label = blender_label("Properties")
        first = run.clicks[0][0] if run.clicks else run.cue
        ripples = tuple((at, self._to_window(point)) for at, point in run.clicks)
        legs = tuple(self._window_leg(leg) for leg in run.legs + run.back)
        editors.append(EditorMark(area.ui_type, run.area_key, color, label=label, started_at=demo.started,
                                  frame_at=first, tab=run.tab_rect if area.type == "PROPERTIES" else None,
                                  pointer=EditorPointer(legs, demo.started, color, texture, ripples=ripples),
                                  rate=demo.speed, hold=elapsed if demo.frozen else -1.))

    def _draw_track(self, demo: Demo, now: float, unit: float, reduced: bool, safe: Rect, dl: imgui.DrawList,
                    fallback_avatar: int, editors: list[EditorMark], positions: dict[int, Point],
                    avoid: tuple[Rect, ...]) -> dict:
        """One hero's pointer and cues; returns what it drew, for checks."""
        elapsed = demo.elapsed(now)
        step = demo.step
        font = self.app.font_manager.bold_font
        middle = (safe[0] + safe[2] * .5, safe[1] + safe[3] * .45)
        key = (demo.id, demo.run)
        run = self._runs.get(demo.id)
        if run is None or run.key != key:
            start = self._pointers.get(demo.id) or guide_motion.nudge(
                (safe[0] + safe[2] * (.8 - .12 * min(demo.slot, 2)), safe[1] + safe[3] * (.2 + .1 * min(demo.slot, 2))),
                (safe[2] * .08, safe[3] * .08), key)
            feel = hand_motion.hand_feel(str(demo.speaker.get("role_id") or ""), demo.actor)
            run = self._runs[demo.id] = _Run(key, demo_actions.target(step, demo.focus), start, feel=feel)
        target = run.target
        color = hero_color(demo.slot)
        playing = demo.status == "playing"
        taken = demo.user_run == demo.run
        others = tuple(point for track, point in positions.items() if track != demo.id)
        if target.tab and playing and not taken:
            run = self._runs[demo.id] = self._editor_run(demo, run, elapsed, unit, reduced, others)
        # A step the hand does in the Properties editor; without one in reach it points from the viewport's edge.
        editor = run.stage in _EDITOR_STAGES and not taken
        area = self._properties_area() if target.tab and not editor else None
        region = self._region_rect(area) if area is not None else None
        if editor:
            goal = run.aim or run.start
        elif target.tab:
            # The pointer leaves the viewport toward the Properties editor, which shows the tab.
            goal = ((safe[0] + safe[2] - 34. * unit, (region[1] + 60. * unit) if region else middle[1])
                    if region is not None else (safe[0] + safe[2] - 34. * unit, middle[1]))
            if playing and not taken and elapsed >= run.cue and not run.tab_switched and area is not None:
                self._runs[demo.id] = run = replace(run, tab_switched=True)
                self._schedule(lambda area=area, tab=target.tab: self._switch_tab(area, tab))
            if area is not None and playing:
                label = " › ".join(blender_label(word) for word in step.path) or step_caption(step)
                editors.append(EditorMark("PROPERTIES", area.as_pointer(), color, label=label,
                                          started_at=now - min(elapsed, run.cue), frame_at=run.cue))
        else:
            goal = self._screen(target.point, middle)
        # A hand lands near the point, not on the same pixel every time.
        if not editor:
            goal = guide_motion.nudge(goal, (6. * unit, 5. * unit), key)
        if not step.drag and target.point is not None:
            # A hero aiming where an earlier hero aims stands a little beside it, so both portraits show.
            crowd = sum(1 for other, other_run in self._runs.items()
                        if other < demo.id and other_run.target.point is not None
                        and sum((a - b) ** 2 for a, b in zip(other_run.target.point, target.point)) < .15 ** 2)
            if crowd:
                goal = (goal[0] + 34. * unit * crowd, goal[1] + 26. * unit * crowd)
        if taken:
            # The hero steps aside and watches the user do the step, staying in the scene and off the
            # card and bar the user reads (its portrait and the chip under it).
            aside = goal[0] + 64. * unit
            goal = (aside if aside < safe[0] + safe[2] - 120. * unit else goal[0] - 120. * unit,
                    max(safe[1] + 40. * unit, goal[1] - 46. * unit))
            width, height = guide_chip_size(GuideChipSpec(self._waiting_text(demo)), font, unit)
            goal = agent_marks.keep_clear(goal, (-6. * unit, -4. * unit, 46. * unit + width, 52. * unit + height),
                                          avoid, safe, 12. * unit)
        end = self._screen(target.end, goal) if target.end is not None and not taken else None
        if end is not None:
            dx, dy = end[0] - goal[0], end[1] - goal[1]
            length = (dx * dx + dy * dy) ** .5
            reach = 70. * unit
            if length < reach:
                # The geometry moves less than the hand does; a person still drags a visible distance.
                direction = (dx / length, dy / length) if length > 1e-3 else (1., 0.)
                end = (goal[0] + direction[0] * reach, goal[1] + direction[1] * reach)
        if run.aim is None and not taken and not editor:
            run = self._runs[demo.id] = self._plan(demo, run, goal, end, elapsed, unit, reduced, others)
        pointer, legs = self._hand_point(run, goal, elapsed, now, unit, reduced)
        if taken:
            pointer, legs = goal, ()
        drag = 0.
        if end is not None and step.drag:
            first, last = run.drag
            drag = 1. if demo.results[demo.index] is not None else max(0., min(1., (elapsed - first) / (last - first)))
            if drag > 0:
                pivot = self._pivot(run.target)
                head = hand_motion.drag_point(goal, end, drag, key, unit, pivot=pivot)
                # The hand holds the drag's end until it backs off from the change.
                if drag < 1. or elapsed < run.act + .25 or reduced:
                    pointer, legs = head, ()
                draw_drag_line(dl, goal, end, drag, unit=unit, color=color, head=head, pivot=pivot)
        if playing and not taken and not editor and demo.waiting in {"busy", "mode"} and not legs:
            # Waiting for another hero, the hand now and then glances toward it.
            other = positions.get(demo.waiting_for)
            if other is not None:
                dx, dy = other[0] - pointer[0], other[1] - pointer[1]
                length = (dx * dx + dy * dy) ** .5
                phase = (now + (demo.id % 7) * .45) % _GLANCE[0]
                look = math.sin(math.pi * phase / _GLANCE[1]) ** 2 if phase < _GLANCE[1] else 0.
                if length > 1. and look:
                    reach = min(10. * unit, length * .2) * look
                    pointer = (pointer[0] + dx / length * reach, pointer[1] + dy / length * reach)
        self._pointers[demo.id] = pointer
        cue_at = run.cue
        # A step in another editor shows its path and clicks there (``_editor_mark``).
        cued = (playing and elapsed >= cue_at and not taken and not editor
                and demo.waiting not in {"busy", "mode", "user"})
        if cued and not demo.waiting:
            # The click lands when the keys show: two rings from the target, at the demo's own pace.
            draw_guide_ripple(dl, goal, agent_marks.ripple(cue_at, elapsed, duration=_RIPPLE, reduced=reduced),
                              unit=unit, color=color)
        caps = key_caps_size(step.keys, font, unit) if cued else (0., 0.)
        chip = GuideChipSpec(" › ".join(blender_label(word) for word in step.path), color=color) if cued and step.path else None
        chip_size = guide_chip_size(chip, font, unit) if chip is not None else (0., 0.)
        gap = 6. * unit if caps[1] and chip is not None else 0.
        size = (max(caps[0], chip_size[0]), caps[1] + gap + chip_size[1])
        side = ""
        if size[1] > 0:
            # The side is chosen at the target for the whole step, away from where the drag line goes
            # (or from the nearest other hero), and below only when no value chip shows there.
            behind = (goal[0] - end[0], goal[1] - end[1]) if end is not None and step.drag else None
            if behind is None:
                nearest = min(((other[0] - goal[0], other[1] - goal[1]) for track, other in positions.items()
                               if track != demo.id), key=lambda vector: vector[0] ** 2 + vector[1] ** 2, default=None)
                if nearest is not None and nearest[0] ** 2 + nearest[1] ** 2 < (180. * unit) ** 2:
                    behind = nearest
            side = cue_side(goal, size, safe, unit, seed=key, avoid=behind,
                            sides=CUE_SIDES[:2] if step.value else CUE_SIDES)
            left, top = cue_corner(pointer, size, side, unit)
            right = left + size[0] if side.endswith("left") else None
            if caps[1]:
                draw_key_caps(dl, (right - caps[0] if right is not None else left, top), step.keys, font=font,
                              unit=unit)
            if chip is not None:
                draw_guide_chip(dl, (right - chip_size[0] if right is not None else left, top + caps[1] + gap,
                                     *chip_size), chip, font=font, unit=unit)
        done = demo.results[demo.index] is not None
        held = playing and step.drag and not taken and not editor and 0. < drag and not done
        if held:
            self._draw_axis(dl, step, run.target, safe, unit)
            draw_mouse(dl, (pointer[0] - 20. * unit, pointer[1] + 2. * unit), unit=unit, color=color)
        elif playing and not taken and not editor and cued and elapsed < cue_at + .3:
            # The click: the left button lights for a moment.
            draw_mouse(dl, (pointer[0] - 20. * unit, pointer[1] + 2. * unit), unit=unit, color=color,
                       alpha=1. - (elapsed - cue_at) / .3)
        if playing and step.value and not taken and not editor and (drag > 0 or done):
            eased = guide_motion.minimum_jerk(guide_motion.skew(drag, .42)) if not done else 1.
            value = partial_value(step.value, eased)
            axis = step.keys[1] if len(step.keys) > 1 and step.keys[1] in _AXIS_COLORS else ""
            if axis:
                value = _T("{value} · along {axis}", GUIDE_TCTX).format(value=value, axis=axis)
            draw_value_chip(dl, (pointer[0], pointer[1] + 34. * unit), value, font=font, unit=unit, color=color)
        if playing:
            texture = self._avatar(demo, fallback_avatar)
            if editor:
                self._editor_mark(demo, run, elapsed, color, texture, editors)
            # A hero that waits (for another hero, or the user's go-ahead) turns an arc around its portrait.
            spin = (now * 3.5) % math.tau if demo.waiting in {"busy", "mode", "approve"} and not reduced else -1.
            draw_guide_pointer(dl, pointer, GuidePointerSpec(color=color, avatar=texture, spin=spin), font=font,
                               unit=unit,
                               trail=guide_motion.path_trail(legs, elapsed, unit) if legs and not drag and not taken else ())
            waiting = self._waiting_text(demo)
            crew = CREW.get(demo.session_id)
            if not waiting and crew is not None and len(crew.members) >= 3:
                # In a crew of three or more, each pointer carries its hero's name: colors alone blur together.
                # Heroes building one thing work close together, so a chip that would cover another moves below it.
                spec = GuideChipSpec(self._hero_name(demo), color=color)
                width, height = guide_chip_size(spec, font, unit)
                x = pointer[0] + 36. * unit
                if x + width > safe[0] + safe[2]:
                    x = pointer[0] - 8. * unit - width
                y = pointer[1] + 44. * unit
                chips = self._name_chips
                for _attempt in range(len(chips)):
                    clash = next((chip for chip in chips if x < chip[0] + chip[2] and chip[0] < x + width
                                  and y < chip[1] + chip[3] + 3. * unit and chip[1] < y + height + 3. * unit), None)
                    if clash is None:
                        break
                    y = clash[1] + clash[3] + 4. * unit
                chips.append((x, y, width, height))
                draw_guide_chip(dl, (x, y, width, height), spec, font=font, unit=unit)
            if waiting:
                spec = GuideChipSpec(waiting, color=color)
                width, height = guide_chip_size(spec, font, unit)
                x = pointer[0] + 36. * unit
                if x + width > safe[0] + safe[2]:
                    x = pointer[0] - 8. * unit - width
                draw_guide_chip(dl, (x, pointer[1] + 44. * unit, width, height), spec, font=font, unit=unit)
        return dict(id=demo.id, index=demo.index, run=demo.run, status=demo.status, elapsed=round(elapsed, 2),
                    start=run.start, pointer=pointer, goal=goal, end=end, cue=side, keys=step.keys, path=step.path,
                    frozen=demo.frozen, speed=demo.speed,
                    results=[None if result is None else result.ok for result in demo.results],
                    tab=target.tab, tab_switched=run.tab_switched, switched=self.switched, waiting=demo.waiting,
                    feel=run.feel.name, strokes=len(run.legs), beats=(round(run.cue, 2), round(run.act, 2), round(run.end, 2)),
                    stage=run.stage, borrowed=run.borrowed, area=run.area_key,
                    clicks=[(round(at, 2), point) for at, point in run.clicks],
                    events=[(round(at, 2), kind, value, index in run.done)
                            for index, (at, kind, value) in enumerate(run.events)],
                    lit=dict(self._lit), lent=dict(self._borrowed),
                    controls=dict(self.control_rects))

    def _switch_tab(self, area: bpy.types.Area, tab: str) -> None:
        """Open the step's Properties tab, as the person clicking it would; the area was read while drawing."""
        try:
            area.spaces.active.context = tab
            area.tag_redraw()
            self.switched = (tab, area.spaces.active.context)
        except (AttributeError, ReferenceError, RuntimeError, TypeError):
            # The active object may not offer the tab (a modifier tab without an object).
            self.switched = (tab, "")
            logger.debug("The demo could not open the %s tab", tab)

    # ------------------------------------------------------------------ the caption bar (one hero)

    def _labels(self) -> DemoBarLabels:
        return DemoBarLabels(_T("Pause", GUIDE_TCTX), _T("Play", GUIDE_TCTX), _T("Replay this step", GUIDE_TCTX),
                             _T("Speed", GUIDE_TCTX), _T("Stop", GUIDE_TCTX), _T("Watch again", GUIDE_TCTX),
                             _T("Try it yourself", GUIDE_TCTX), _T("Close", GUIDE_TCTX),
                             finish=_T("Finish now", GUIDE_TCTX),
                             hero=_T("Do this step yourself, or write to the hero", GUIDE_TCTX),
                             task=_T("Whole task", GUIDE_TCTX))

    def _undo_steps(self, demo: Demo) -> tuple[int, ...]:
        return tuple(result.undo for result in demo.results if result is not None and result.ok)

    def _spec(self, demo: Demo, avatar: int) -> DemoBarSpec:
        labels = self._labels()
        total = len(demo.steps)
        speed = format(demo.speed, "g") + "x"
        if demo.status == "playing":
            state = DemoBarState.PAUSED if demo.paused else DemoBarState.PLAYING
            count = f"{demo.index + 1} / {total}" if total > 1 else ""
            text = _T("Waiting for your hand…", GUIDE_TCTX) if demo.held else step_caption(demo.step)
            approve = _T("Go · Enter", GUIDE_TCTX) if demo.waiting == "approve" else ""
            return DemoBarSpec(text, labels, state, count, speed, avatar, approve=approve,
                               hero=not demo.single and bool(avatar))
        undo = self._undo_steps(demo)
        reversible = not self._busy and demo_actions.newest(undo) and not any(
            result is not None and result.by_user for result in demo.results)
        if demo.status == "finished":
            text = (_T("Demo done · {count} steps", GUIDE_TCTX).format(count=total) if total > 1
                    else step_caption(demo.step))
            single = demo.single
            return DemoBarSpec(text, labels, DemoBarState.ENDED, avatar=avatar, can_again=reversible and not single,
                               can_try=reversible and not single, can_task=not single and self._replayable(demo),
                               note="" if reversible or single else _T(
                                   "Other changes came after it; use Ctrl+Z to step back", GUIDE_TCTX))
        failed = demo.status == "failed"
        result = demo.results[demo.index]
        if demo.reason == "message":
            text = _T("Got your message · stopped after step {index}", GUIDE_TCTX).format(index=demo.done_steps())
        else:
            text = (_T("Step {index} did not work", GUIDE_TCTX) if failed else
                    _T("Stopped at step {index}", GUIDE_TCTX)).format(index=demo.index + 1)
        return DemoBarSpec(text, labels, DemoBarState.STOPPED, f"{demo.done_steps()} / {total}", speed, avatar,
                           note=result.note if failed and result is not None else "")

    def _dock_top(self, safe: Rect, left: float, right: float) -> float:
        """The top of the docks Studio keeps along the bottom of the scene (the hero bar and the card row)
        under the bar's span; cards a selection opens float elsewhere and do not count."""
        app = self.app
        rects = []
        bar = app.__dict__.get("role_command_bar")
        if bar is not None and bar.window_rect:
            rects.append(tuple(bar.window_rect))
        cards = app.__dict__.get("action_cards")
        if cards is not None and cards._context_ui is not None:
            rects.extend(tuple(rect) for rect in cards._context_ui.rects)
        bottom = safe[1] + safe[3]
        tops = [rect[1] for rect in rects if len(rect) == 4 and rect[0] < right and rect[0] + rect[2] > left
                and rect[1] > safe[1] + safe[3] * .55]
        return min([bottom, *tops])

    def _place(self, width: float, height: float, safe: Rect, unit: float) -> tuple[float, float, float]:
        width = min(width, safe[2] - 24. * unit)
        left = safe[0] + (safe[2] - width) * .5
        top = self._dock_top(safe, left, left + width) - height - 16. * unit
        return left, top, width

    def place_bar(self, width: float, height: float, safe: Rect, unit: float) -> tuple[float, float, float]:
        """Where a bar of this size sits: centered above Studio's docks (left, top, width); the replay's too."""
        return self._place(width, height, safe, unit)

    def screen_point(self, point: tuple[float, float, float] | None, fallback: Point) -> Point:
        """A world point in Studio's viewport coordinates (``fallback`` when it is not in front of the view)."""
        return self._screen(point, fallback)

    def _draw_bar(self, demo: Demo, unit: float, safe: Rect, avatar: int) -> None:
        spec = self._spec(demo, avatar)
        fonts = DemoBarFonts(self.app.font_manager.bold_font, self.app.font_manager.medium_font)
        width, height = demo_bar_size(spec, fonts, unit=unit)
        left, top, width = self._place(width, height, safe, unit)
        self.bar_rect = (left, top, width, height)
        imgui.set_next_window_pos((left, top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height + 12. * unit), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        try:
            ident = f"##AgentDemo:{demo.id}"
            if imgui.begin(ident, False, _FLAGS):
                imgui.set_cursor_screen_pos((left, top))
                result = draw_demo_bar(ident, spec, fonts, (width, height), unit=unit)
                for key, (x, y, w, h) in result.controls.items():
                    self.control_rects["demo:" + key] = ((x, y), (x + w, y + h))
                self._answer(demo, result.action)
            imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _answer(self, demo: Demo, action: DemoBarAction) -> None:
        if action is DemoBarAction.PAUSE:
            DEMO.pause(demo.id, True)
        elif action is DemoBarAction.PLAY:
            DEMO.pause(demo.id, False)
        elif action is DemoBarAction.SPEED:
            index = SPEEDS.index(demo.speed) if demo.speed in SPEEDS else 1
            self._set_speed(demo, SPEEDS[(index + 1) % len(SPEEDS)])
        elif action is DemoBarAction.STOP:
            if DEMO.stop(demo.id):
                self._journal_user(demo, _T("You stopped the demo", GUIDE_TCTX))
        elif action is DemoBarAction.CLOSE:
            DEMO.close(demo.id)
        elif action is DemoBarAction.REPLAY:
            self._replay_step(demo)
        elif action is DemoBarAction.APPROVE:
            DEMO.approve(demo.id)
        elif action is DemoBarAction.FINISH:
            DEMO.rush(demo.id)
        elif action is DemoBarAction.HERO:
            self.open_hero_menu(demo.id)
        elif action in {DemoBarAction.AGAIN, DemoBarAction.TRY}:
            self._take_back(demo, try_it=action is DemoBarAction.TRY)
        elif action is DemoBarAction.TASK:
            self.app.agent_presence.start_replay(demo.session_id)

    def _set_speed(self, demo: Demo, speed: float) -> None:
        """A speed chosen while it plays is the conversation's speed from now on."""
        DEMO.set_session_speed(demo.session_id, speed)
        service = self.app.agent_panel.service
        session = service.get_session(demo.session_id)
        if session is not None:
            service.set_demo_pace(demo.session_id, speed, session.demo_step)

    # ------------------------------------------------------------------ the stage bar (several heroes)

    def _row(self, demo: Demo, avatar: int) -> StageRow:
        total = len(demo.steps)
        name = self._hero_name(demo)
        color = hero_color(demo.slot)
        count = f"{min(demo.index + 1, total)} / {total}"
        if demo.status == "finished":
            return StageRow(str(demo.id), name, _T("Done · {count} steps", GUIDE_TCTX).format(count=total), "",
                            avatar, color, StageRowTone.DONE)
        if demo.status != "playing":
            text = (_T("Got your message", GUIDE_TCTX) if demo.reason == "message" else
                    _T("Step {index} did not work", GUIDE_TCTX).format(index=demo.index + 1) if demo.status == "failed"
                    else _T("Stopped at step {index}", GUIDE_TCTX).format(index=demo.index + 1))
            return StageRow(str(demo.id), name, text, count, avatar, color, StageRowTone.PAUSED)
        if demo.user_run == demo.run:
            return StageRow(str(demo.id), name, _T("Your turn: {step}", GUIDE_TCTX).format(step=demo.step.caption),
                            count, avatar, color, StageRowTone.USER)
        waiting = self._waiting_text(demo)
        if waiting:
            return StageRow(str(demo.id), name, f"{step_caption(demo.step)} · {waiting}", count, avatar, color,
                            StageRowTone.WAITING if not demo.paused else StageRowTone.PAUSED)
        return StageRow(str(demo.id), name, step_caption(demo.step), count, avatar, color)

    def _draw_stage(self, tracks: tuple[Demo, ...], unit: float, safe: Rect, avatar: int) -> None:
        playing = [demo for demo in tracks if demo.status == "playing"]
        ended = not playing
        heroes = len({demo.actor for demo in tracks})
        if ended:
            title = _T("Demo done · {count} steps", GUIDE_TCTX).format(count=sum(len(demo.steps) for demo in tracks))
        elif self._held:
            title = _T("Waiting for your hand…", GUIDE_TCTX)
        else:
            title = _T("Demo · {count} heroes", GUIDE_TCTX).format(count=heroes)
        waiting = DEMO.awaiting(tracks[-1].session_id)
        approve = ""
        if waiting is not None:
            approve = _T("Go · {name}", GUIDE_TCTX).format(name=self._hero_name(waiting))
        lead = playing[-1] if playing else tracks[-1]
        labels = StageBarLabels(_T("Pause", GUIDE_TCTX), _T("Play", GUIDE_TCTX), _T("Speed", GUIDE_TCTX),
                                _T("Finish now", GUIDE_TCTX), _T("Stop", GUIDE_TCTX), _T("Close", GUIDE_TCTX),
                                _T("Pause only this hero, do its step yourself, or write to it", GUIDE_TCTX),
                                task=_T("Whole task", GUIDE_TCTX) if ended and self._replayable(tracks[-1]) else "")
        spec = StageBarSpec(title, tuple(self._row(demo, self._avatar(demo, avatar)) for demo in tracks), labels,
                            paused=bool(playing) and all(demo.paused for demo in playing),
                            speed=format(lead.speed, "g") + "x", approve=approve, ended=ended)
        fonts = DemoBarFonts(self.app.font_manager.bold_font, self.app.font_manager.medium_font)
        width, height = stage_bar_size(spec, fonts, unit=unit)
        left, top, width = self._place(width, height, safe, unit)
        self.bar_rect = (left, top, width, height)
        imgui.set_next_window_pos((left, top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height + 12. * unit), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        try:
            ident = f"##AgentStage:{tracks[0].session_id}"
            if imgui.begin(ident, False, _FLAGS):
                imgui.set_cursor_screen_pos((left, top))
                result = draw_stage_bar(ident, spec, fonts, (width, height), unit=unit)
                for key, (x, y, w, h) in result.controls.items():
                    self.control_rects["stage:" + key] = ((x, y), (x + w, y + h))
                self._answer_stage(tracks, result.action, result.row)
            imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _answer_stage(self, tracks: tuple[Demo, ...], action: StageBarAction, row: str) -> None:
        session_id = tracks[-1].session_id
        if action is StageBarAction.APPROVE:
            DEMO.approve(session_id=session_id)
        elif action in {StageBarAction.PAUSE, StageBarAction.PLAY}:
            DEMO.pause_session(session_id, action is StageBarAction.PAUSE)
            self._journal_user(tracks[-1], _T("You paused everyone" if action is StageBarAction.PAUSE
                                              else "You let everyone go on", GUIDE_TCTX))
        elif action is StageBarAction.SPEED:
            lead = tracks[-1]
            index = SPEEDS.index(lead.speed) if lead.speed in SPEEDS else 1
            self._set_speed(lead, SPEEDS[(index + 1) % len(SPEEDS)])
        elif action is StageBarAction.FINISH:
            DEMO.rush_session(session_id)
        elif action is StageBarAction.STOP:
            for demo in tracks:
                DEMO.stop(demo.id)
            self._journal_user(tracks[-1], _T("You stopped the demo", GUIDE_TCTX))
        elif action is StageBarAction.CLOSE:
            for demo in tracks:
                DEMO.close(demo.id)
        elif action is StageBarAction.TASK:
            self.app.agent_presence.start_replay(session_id)
        elif action is StageBarAction.ROW and row.isdigit():
            self.open_hero_menu(int(row))

    # ------------------------------------------------------------------ heroes building at once

    def _draw_parked(self, crew: CrewState, tracks: tuple[Demo, ...], now: float, unit: float, reduced: bool,
                     safe: Rect, dl: imgui.DrawList, avatar: int) -> None:
        """Every hero of a crew has a pointer on stage from the start: one that is not changing the scene right now
        (it thinks, waits for its turn, or the crew paused) waits, dimmed, where its share stands, with its name and
        what it does. A crew of six shows six pointers."""
        if not crew.working and not crew.blocked:
            return
        font = self.app.font_manager.medium_font
        # The parts of one thing share a spot: their pointers stand on a ring around it on screen, far enough apart
        # that each portrait and name reads on its own, whatever the zoom.
        shared: dict[tuple[float, float, float], list[str]] = {}
        for member in crew.members:
            if member.spot is not None:
                shared.setdefault(member.spot, []).append(member.actor)
        for member in crew.members:
            if member.spot is None or member.status not in {"thinking", "stopped"}:
                continue
            if self._member_track(tracks, crew.session_id, member.actor) is not None:
                continue  # Its own track draws it while it changes the scene.
            point = self._screen(member.spot, (-1., -1.))
            group = shared.get(member.spot, [member.actor])
            if len(group) > 1 and point[0] >= 0.:
                turn = math.tau * group.index(member.actor) / len(group) - math.pi * .5
                ring = _PARKED_RING * unit * max(1., len(group) / 4.)
                point = (point[0] + math.cos(turn) * ring * 1.6, point[1] + math.sin(turn) * ring)
            if point[0] < safe[0] or point[1] < safe[1] or point[0] > safe[0] + safe[2] or point[1] > safe[1] + safe[3]:
                continue
            color = hero_color(DEMO.slot(crew.session_id, member.actor))
            texture = (speaker_texture(str(member.speaker.get("avatar", ""))) if member.speaker.get("avatar")
                       else avatar)
            # A slow arc around the portrait: the hero is busy elsewhere (thinking), not idle.
            # It turns at the interface profile's pace, however often the view draws.
            spin = -1. if reduced or crew.blocked else (effects_policy.animation_time(now) * 2.) % math.tau
            draw_guide_pointer(dl, point, GuidePointerSpec(color=color, avatar=texture, spin=spin), font=font,
                               unit=unit, alpha=.55)
            name = display_speaker_name(member.speaker, active_locale()) if member.speaker.get("name") else member.name
            doing = (_T("Paused", GUIDE_TCTX) if crew.blocked else
                     _T("Waiting for its turn", GUIDE_TCTX) if crew.taking_turns else _T("Thinking", GUIDE_TCTX))
            spec = GuideChipSpec(f"{name} · {doing}", color=color)
            width, height = guide_chip_size(spec, font, unit)
            x = point[0] + 36. * unit
            if x + width > safe[0] + safe[2]:
                x = point[0] - 8. * unit - width
            y = point[1] + 44. * unit
            for _attempt in range(len(self._name_chips)):
                clash = next((chip for chip in self._name_chips if x < chip[0] + chip[2] and chip[0] < x + width
                              and y < chip[1] + chip[3] + 3. * unit and chip[1] < y + height + 3. * unit), None)
                if clash is None:
                    break
                y = clash[1] + clash[3] + 4. * unit
            self._name_chips.append((x, y, width, height))
            draw_guide_chip(dl, (x, y, width, height), spec, font=font, unit=unit)

    @staticmethod
    def _member_track(tracks: tuple[Demo, ...], session_id: str, actor: str) -> Demo | None:
        """The hero's change on stage now (its newest playing track), if any."""
        return next((demo for demo in reversed(tracks) if demo.session_id == session_id and demo.actor == actor
                     and demo.status == "playing"), None)

    def _crew_row(self, crew: CrewState, member: CrewMember, track: Demo | None, fallback: int) -> StageRow:
        """A hero building at once: what it builds, what it does or waits for, and how many changes it made."""
        label = member.label or member.name
        slot = track.slot if track is not None else DEMO.slot(crew.session_id, member.actor)
        avatar = speaker_texture(str(member.speaker.get("avatar", ""))) if member.speaker.get("avatar") else fallback
        name = display_speaker_name(member.speaker, active_locale()) if member.speaker.get("name") else member.name
        count = _T("{count} changes", GUIDE_TCTX).format(count=member.changes) if member.changes else ""
        tone = StageRowTone.PLAYING
        if track is not None:
            waiting = self._waiting_text(track)
            doing = step_caption(track.step) or _T("Changing the scene", GUIDE_TCTX)
            text = " · ".join(part for part in (label, doing, waiting) if part)
            tone = (StageRowTone.PAUSED if track.paused else StageRowTone.WAITING if waiting
                    else StageRowTone.PLAYING)
        elif member.status == "thinking":
            state = _T("Paused by you", GUIDE_TCTX) if member.paused else _T("Thinking…", GUIDE_TCTX)
            text = f"{label} · {state}"
            tone = StageRowTone.PAUSED if member.paused else StageRowTone.PLAYING
        else:
            text = f"{label} · " + {"done": _T("Done", GUIDE_TCTX), "failed": _T("Did not finish", GUIDE_TCTX),
                                    "undone": _T("Undone by you", GUIDE_TCTX)}.get(member.status,
                                                                                   _T("Stopped", GUIDE_TCTX))
            tone = StageRowTone.DONE if member.status == "done" else StageRowTone.PAUSED
        return StageRow("crew:" + member.actor, name, text, count, avatar, hero_color(slot), tone)

    def _draw_crew(self, crew: CrewState, tracks: tuple[Demo, ...], unit: float, safe: Rect, avatar: int,
                   top: float | None) -> None:
        """The stage bar of heroes building at once, at the top of the scene so it covers none of their work."""
        own = tuple(demo for demo in tracks if demo.session_id == crew.session_id)
        playing = [demo for demo in own if demo.status == "playing"]
        actors = {member.actor for member in crew.members}
        rows = [self._crew_row(crew, member, self._member_track(own, crew.session_id, member.actor), avatar)
                for member in crew.members]
        rows += [self._row(demo, self._avatar(demo, avatar)) for demo in own if demo.actor not in actors]
        count = len(crew.members)
        ended = not crew.working and not playing
        if crew.blocked:
            title = (_T("{count} heroes paused · Genesis CP ran out", GUIDE_TCTX) if crew.blocked == "balance" else
                     _T("{count} heroes paused · sign in again", GUIDE_TCTX)).format(count=count)
        elif ended:
            title = _T("Done · {count} heroes", GUIDE_TCTX).format(count=count)
        elif self._held:
            title = _T("Waiting for your hand…", GUIDE_TCTX)
        elif crew.taking_turns:
            title = _T("{count} heroes · taking turns, the model is busy", GUIDE_TCTX).format(count=count)
        else:
            title = _T("{count} heroes at once", GUIDE_TCTX).format(count=count)
        waiting = DEMO.awaiting(crew.session_id)
        approve = _T("Go · {name}", GUIDE_TCTX).format(name=self._hero_name(waiting)) if waiting is not None else ""
        if crew.blocked:
            # The main button leads to the fix; the task continues by itself once it is done (or from the chat).
            approve = _T("Exchange Genesis CP") if crew.blocked == "balance" else _T("Sign In")
        lead = playing[-1] if playing else own[-1] if own else None
        speed = lead.speed if lead is not None else self._session_speed(crew.session_id)
        labels = StageBarLabels(_T("Pause", GUIDE_TCTX), _T("Play", GUIDE_TCTX), _T("Speed", GUIDE_TCTX),
                                _T("Finish now", GUIDE_TCTX), _T("Stop", GUIDE_TCTX), _T("Close", GUIDE_TCTX),
                                _T("Pause only this hero, write to it, or undo its round", GUIDE_TCTX),
                                task=_T("Whole task", GUIDE_TCTX) if ended and JOURNAL.latest(crew.session_id)
                                is not None else "")
        paused = all(member.paused for member in crew.members if member.status == "thinking") and any(
            member.status == "thinking" for member in crew.members)
        spec = StageBarSpec(title, tuple(rows), labels, paused=paused, speed=format(speed, "g") + "x",
                            approve=approve, ended=ended)
        fonts = DemoBarFonts(self.app.font_manager.bold_font, self.app.font_manager.medium_font)
        width, height = stage_bar_size(spec, fonts, unit=unit)
        width = min(width, safe[2] - 24. * unit)
        left = safe[0] + (safe[2] - width) * .5
        bar_top = safe[1] + 8. * unit if top is None else top
        self.bar_rect = (left, bar_top, width, height)
        imgui.set_next_window_pos((left, bar_top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height + 12. * unit), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        try:
            ident = f"##AgentCrew:{crew.session_id}"
            if imgui.begin(ident, False, _FLAGS):
                imgui.set_cursor_screen_pos((left, bar_top))
                result = draw_stage_bar(ident, spec, fonts, (width, height), unit=unit)
                for key, (x, y, w, h) in result.controls.items():
                    self.control_rects["stage:" + key] = ((x, y), (x + w, y + h))
                self._answer_crew(crew, own, result.action, result.row)
            imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _session_speed(self, session_id: str) -> float:
        session = self.app.agent_panel.service.get_session(session_id)
        return session.demo_speed if session is not None and session.demo_speed in SPEEDS else 1.

    def _answer_crew(self, crew: CrewState, tracks: tuple[Demo, ...], action: StageBarAction, row: str) -> None:
        session_id = crew.session_id
        if action is StageBarAction.APPROVE and crew.blocked:
            # Exchange Genesis CP, or log in: the account page of Settings.
            app = self.app
            app.schedule_action(lambda _context: app.settings_panel.open_unified("account"))
            return
        if action is StageBarAction.APPROVE:
            DEMO.approve(session_id=session_id)
        elif action in {StageBarAction.PAUSE, StageBarAction.PLAY}:
            paused = action is StageBarAction.PAUSE
            DEMO.pause_session(session_id, paused)
            for member in crew.members:
                CREW.pause(session_id, member.actor, paused)
            JOURNAL.record(session_id, "user", _T("You paused everyone" if paused else "You let everyone go on",
                                                  GUIDE_TCTX))
        elif action is StageBarAction.SPEED:
            speed = tracks[-1].speed if tracks else self._session_speed(session_id)
            index = SPEEDS.index(speed) if speed in SPEEDS else 1
            DEMO.set_session_speed(session_id, SPEEDS[(index + 1) % len(SPEEDS)])
            service = self.app.agent_panel.service
            session = service.get_session(session_id)
            if session is not None:
                service.set_demo_pace(session_id, SPEEDS[(index + 1) % len(SPEEDS)], session.demo_step)
        elif action is StageBarAction.FINISH:
            DEMO.rush_session(session_id)
        elif action is StageBarAction.STOP:
            # Everyone stops: the heroes' changes on stage and the work they are thinking about.
            for demo in tracks:
                DEMO.stop(demo.id)
            self.app.agent_panel.service.stop(session_id)
            JOURNAL.record(session_id, "user", _T("You stopped the demo", GUIDE_TCTX))
        elif action is StageBarAction.CLOSE:
            for demo in tracks:
                DEMO.close(demo.id)
            CREW.clear(session_id)
        elif action is StageBarAction.TASK:
            self.app.agent_presence.start_replay(session_id)
        elif action is StageBarAction.ROW and row.startswith("crew:"):
            self._crew_menu = (session_id, row[len("crew:"):])
            self._menu, self._saying, self._say_text, self._open_menu = 0, False, "", True
        elif action is StageBarAction.ROW and row.isdigit():
            self.open_hero_menu(int(row))

    def _draw_crew_menu(self, unit: float) -> None:
        """What the user can do with a hero building at once: pause only it or write to it while it works, and
        undo its round once it is done."""
        session_id, actor = self._crew_menu
        member = CREW.member(session_id, actor) if actor else None
        if member is None:
            self._crew_menu = ("", "")
            return
        if self._open_menu:
            imgui.open_popup(_HERO_MENU)
            self._open_menu = False
        track = self._member_track(DEMO.tracks(), session_id, actor)
        name = display_speaker_name(member.speaker, active_locale()) if member.speaker.get("name") else member.name
        height = 36. * unit
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (8. * unit, 8. * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (6. * unit, 6. * unit))
        try:
            if not imgui.begin_popup(_HERO_MENU):
                self._crew_menu, self._saying, self._close_menu = ("", ""), False, False
                return
            try:
                if self._close_menu:
                    imgui.close_current_popup()
                    self._crew_menu, self._saying, self._close_menu = ("", ""), False, False
                    return
                rows: list[tuple[str, str, str]] = []
                working = member.status == "thinking"
                if working:
                    held = member.paused or (track is not None and track.paused)
                    rows.append(("play", _T("Go on", GUIDE_TCTX), "") if held else
                                ("pause", _T("Pause only {name}", GUIDE_TCTX).format(name=name), ""))
                    rows.append(("say", _T("Write to {name}", GUIDE_TCTX).format(name=name), "material_symbols/forum"))
                elif member.status != "undone" and demo_rollback.can_roll_back(session_id, actor):
                    rows.append(("undo", _T("Undo {name}'s round", GUIDE_TCTX).format(name=name),
                                 "material_symbols/undo"))
                if not rows:
                    rows.append(("none", _T("Nothing to do with {name} now", GUIDE_TCTX).format(name=name), ""))
                width = max(scene_button_width(label, unit=unit, label_size=ACTION.px, icon=bool(icon))
                            for _key, label, icon in rows)
                width = max(width, 280. * unit if self._saying else width)
                imgui.push_font(self.app.font_manager.bold_font, ACTION.px * unit)
                try:
                    for key, label, icon in rows:
                        glyph = {"pause": "pause", "play": "play"}.get(key, "")
                        if scene_button(f"##DemoCrewMenu:{key}", label, icon=icon, glyph=glyph, size=(width, height),
                                        unit=unit, kind="row", label_size=ACTION.px, enabled=key != "none"):
                            self._crew_action(member, track, name, key)
                        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                        self.control_rects[f"hero-menu:{key}"] = (tuple(lo), tuple(hi))
                finally:
                    imgui.pop_font()
                if self._saying:
                    self._draw_crew_say(session_id, member, name, width)
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _crew_action(self, member: CrewMember, track: Demo | None, name: str, key: str) -> None:
        session_id = self._crew_menu[0]
        if key in {"pause", "play"}:
            paused = key == "pause"
            CREW.pause(session_id, member.actor, paused)
            if track is not None:
                DEMO.pause(track.id, paused)
            JOURNAL.record(session_id, "user", (_T("You paused {name}", GUIDE_TCTX) if paused else
                                                _T("You let {name} go on", GUIDE_TCTX)).format(name=name),
                           speaker=dict(member.speaker))
        elif key == "say":
            self._saying = True
            return
        elif key == "undo":
            caption = _T("You undid {name}'s round", GUIDE_TCTX).format(name=name)
            actor, override = member.actor, self._override()

            def undo() -> None:
                result = demo_rollback.roll_back(session_id, actor, override, caption)
                if result.changed:
                    CREW.set_status(session_id, actor, "undone")
                    self.app.push_info_message(_T("Undid {name}'s round: {removed} removed, {restored} put back",
                                                  GUIDE_TCTX).format(name=name, removed=len(result.removed),
                                                                     restored=len(result.restored)))
                else:
                    self.app.push_info_message(_T("Nothing of {name}'s is left to undo", GUIDE_TCTX).format(name=name))
            self._schedule(undo)
        self._crew_menu = ("", "")
        imgui.close_current_popup()

    def _draw_crew_say(self, session_id: str, member: CrewMember, name: str, width: float) -> None:
        imgui.set_next_item_width(width)
        if imgui.is_window_appearing() or not imgui.is_any_item_active():
            imgui.set_keyboard_focus_here()
        changed, text = imgui.input_text_with_hint("##DemoCrewSay", _T("Write to {name}…", GUIDE_TCTX).format(
            name=name), self._say_text, imgui.InputTextFlags.ENTER_RETURNS_TRUE)
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        self.control_rects["hero-menu:input"] = (tuple(lo), tuple(hi))
        if not changed:
            self._say_text = text
            return
        note = " ".join(text.split())
        if not note:
            return
        # The note reaches only that hero's own conversation (the squad routes "@name …" to it).
        if not self.app.agent_panel.service.queue_message(session_id, f"@{member.name} {note}", mode="steer"):
            self.app.push_info_message(_T("Cannot send right now", GUIDE_TCTX))
            return
        JOURNAL.record(session_id, "user", _T("You to {name}: {text}", GUIDE_TCTX).format(name=name, text=note[:60]),
                       speaker=dict(member.speaker))
        self._say_text, self._saying, self._crew_menu = "", False, ("", "")
        imgui.close_current_popup()

    # ------------------------------------------------------------------ what the user can do with a hero

    def open_hero_menu(self, demo_id: int) -> None:
        self._menu, self._saying, self._say_text, self._open_menu = demo_id, False, "", True
        self._crew_menu = ("", "")

    def _draw_hits(self, tracks: tuple[Demo, ...], unit: float, avatar: int) -> None:
        """Each playing hero's portrait on its pointer takes a click (and keeps it from the scene)."""
        radius = 13. * unit
        for demo in tracks:
            pointer = self._pointers.get(demo.id)
            if demo.status != "playing" or pointer is None or not self._avatar(demo, avatar):
                continue
            centre = (pointer[0] + 22. * unit, pointer[1] + 28. * unit)
            imgui.set_next_window_pos((centre[0] - radius, centre[1] - radius), imgui.Cond.ALWAYS)
            imgui.set_next_window_size((radius * 2, radius * 2), imgui.Cond.ALWAYS)
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
            imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
            try:
                if imgui.begin(f"##DemoHero:{demo.id}", False, _FLAGS):
                    imgui.set_cursor_screen_pos((centre[0] - radius, centre[1] - radius))
                    if imgui.invisible_button(f"##DemoHeroHit:{demo.id}", (radius * 2, radius * 2)):
                        self.open_hero_menu(demo.id)
                    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                    self.control_rects[f"hero:{demo.id}"] = (tuple(lo), tuple(hi))
                imgui.end()
            finally:
                imgui.pop_style_var(2)

    def _draw_hero_menu(self, unit: float) -> None:
        demo = DEMO.get(self._menu) if self._menu else None
        if demo is None or demo.status != "playing":
            self._menu, self._saying = 0, False
            return
        if self._open_menu:
            imgui.open_popup(_HERO_MENU)
            self._open_menu = False
        name = self._hero_name(demo)
        several = len(DEMO.tracks()) > 1
        height = 36. * unit
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (8. * unit, 8. * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (6. * unit, 6. * unit))
        try:
            if not imgui.begin_popup(_HERO_MENU):
                self._menu, self._saying, self._close_menu = 0, False, False
                return
            try:
                if self._close_menu:
                    imgui.close_current_popup()
                    self._menu, self._saying, self._close_menu = 0, False, False
                    return
                rows: list[tuple[str, str, str]] = []
                if several:
                    rows.append(("play", _T("Go on", GUIDE_TCTX), "") if demo.paused else
                                ("pause", _T("Pause only {name}", GUIDE_TCTX).format(name=name), ""))
                if demo.user_run == demo.run or demo.user_next:
                    rows.append(("back", _T("Let {name} do it", GUIDE_TCTX).format(name=name), ""))
                elif demo.step.action == "tool":
                    pass
                elif demo.results[demo.index] is None and not demo.acting and demo.gated != demo.run:
                    rows.append(("take", _T("I'll do this step", GUIDE_TCTX), "material_symbols/pan_tool_alt"))
                elif demo.index < len(demo.steps) - 1:
                    rows.append(("take", _T("I'll do the next step", GUIDE_TCTX), "material_symbols/pan_tool_alt"))
                rows.append(("say", _T("Write to {name}", GUIDE_TCTX).format(name=name), "material_symbols/forum"))
                width = max(scene_button_width(label, unit=unit, label_size=ACTION.px, icon=bool(icon))
                            for _key, label, icon in rows)
                width = max(width, 280. * unit if self._saying else width)
                imgui.push_font(self.app.font_manager.bold_font, ACTION.px * unit)
                try:
                    for key, label, icon in rows:
                        glyph = {"pause": "pause", "play": "play"}.get(key, "")
                        if scene_button(f"##DemoHeroMenu:{key}", label, icon=icon, glyph=glyph, size=(width, height),
                                        unit=unit, kind="row", label_size=ACTION.px):
                            self._hero_action(demo, key)
                        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                        self.control_rects[f"hero-menu:{key}"] = (tuple(lo), tuple(hi))
                finally:
                    imgui.pop_font()
                if self._saying:
                    self._draw_say(demo, name, width, unit)
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _draw_say(self, demo: Demo, name: str, width: float, unit: float) -> None:
        imgui.set_next_item_width(width)
        if imgui.is_window_appearing() or not imgui.is_any_item_active():
            imgui.set_keyboard_focus_here()
        changed, text = imgui.input_text_with_hint("##DemoHeroSay", _T("Write to {name}…", GUIDE_TCTX).format(name=name),
                                                   self._say_text, imgui.InputTextFlags.ENTER_RETURNS_TRUE)
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        self.control_rects["hero-menu:input"] = (tuple(lo), tuple(hi))
        if changed:
            self._say_text = text
            self._send(demo, name)
        elif text != self._say_text:
            self._say_text = text

    def _send(self, demo: Demo, name: str) -> None:
        """The note goes to the conversation addressed to the hero; the demo stops after its current step."""
        text = " ".join(self._say_text.split())
        if not text:
            return
        service = self.app.agent_panel.service
        if not service.queue_message(demo.session_id, f"@{name} {text}", mode="steer"):
            self.app.push_info_message(_T("Cannot send right now", GUIDE_TCTX))
            return
        self._journal_user(demo, _T("You to {name}: {text}", GUIDE_TCTX).format(name=name, text=text[:60]))
        self._say_text, self._saying, self._menu = "", False, 0
        imgui.close_current_popup()

    def _hero_action(self, demo: Demo, key: str) -> None:
        name = self._hero_name(demo)
        if key == "pause":
            if DEMO.pause(demo.id, True):
                self._journal_user(demo, _T("You paused {name}", GUIDE_TCTX).format(name=name))
        elif key == "play":
            if DEMO.pause(demo.id, False):
                self._journal_user(demo, _T("You let {name} go on", GUIDE_TCTX).format(name=name))
        elif key == "take":
            if self.take_over(demo):
                self._journal_user(demo, _T("You took over: {step}", GUIDE_TCTX).format(step=demo.step.caption))
        elif key == "back":
            self.give_back(demo)
            self._journal_user(demo, _T("You gave the step back to {name}", GUIDE_TCTX).format(name=name))
        elif key == "say":
            self._saying = True
            return
        self._menu = 0
        imgui.close_current_popup()

    def take_over(self, demo: Demo) -> bool:
        """The user does the hero's current step (or its next one when this one has started)."""
        taken = DEMO.take_over(demo.id)
        if not taken:
            self.app.push_info_message(_T("{name} has already started this step", GUIDE_TCTX).format(
                name=self._hero_name(demo)))
        return bool(taken)

    def _show_takeover(self, demo: Demo) -> None:
        """A hands-on guide for the step the user took over: how to do it, and its check completes it."""
        step = demo.step
        check = demo_actions.try_check(step, None, demo_actions.mesh_objects())
        message = step_how(step) or step.caption
        target = demo_actions.target(step, demo.focus) if step.action in {"modifier", "material", "property"} else \
            demo_actions.DemoTarget()
        if target.tab:
            guide_step = GuideStep("editor", "PROPERTIES", message[:200], title=step.caption[:24], tab=target.tab,
                                   offer_help=True, check=check)
        else:
            guide_step = GuideStep("editor", "VIEW_3D", message[:200], title=step.caption[:24], offer_help=True,
                                   check=check)
        guide = PRESENCE.show_guide(demo.session_id, (guide_step,), join=False, hands_on=True)
        if guide is None or not DEMO.attach_guide(demo.id, guide.id):
            DEMO.give_back(demo.id)
            if guide is not None:
                PRESENCE.finish_guide(guide.id, "closed")
            return
        self.takeovers[guide.id] = demo.id
        # The journal keeps what the user's step will touch, as it is now.
        session_id, focus, key = demo.session_id, demo.focus, (demo.id, demo.run)
        self._schedule(lambda: self._keep_before(session_id, step, focus, key))

    def takeover_hero(self, guide_id: int) -> tuple[str, int] | None:
        """The name and portrait of the hero whose step a take-over guide shows, or None."""
        demo = DEMO.get(self.takeovers.get(guide_id, 0))
        return (self._hero_name(demo), self._avatar(demo, 0)) if demo is not None else None

    def give_back(self, demo: Demo) -> None:
        """The hero does the step after all; its guide leaves."""
        guide_id = demo.guide_id
        DEMO.give_back(demo.id)
        if guide_id:
            self.takeovers.pop(guide_id, None)
            guide = PRESENCE.guide()
            if guide is not None and guide.id == guide_id:
                PRESENCE.finish_guide(guide_id, "closed")

    def takeover_ended(self, end: GuideEnd) -> bool:
        """A taken-over step's guide left: done counts the step as the user's, anything else hands it back."""
        demo_id = self.takeovers.pop(end.guide.id, 0)
        if not demo_id:
            return False
        demo = DEMO.get(demo_id)
        if demo is None or demo.guide_id != end.guide.id:
            return True
        if end.reason == "done":
            objects = (demo.focus,) if demo.focus else ()
            DEMO.user_done(demo_id, StepResult(True, "the user did it", objects))
            step, focus, session_id, key = demo.step, demo.focus, demo.session_id, (demo.id, demo.run)
            caption = _T("You did: {step}", GUIDE_TCTX).format(step=step.caption)

            def record() -> None:
                changed = demo_actions.step_objects(step, focus)
                self._journal_step(session_id, "user", caption, step, key, changed, demo_actions.DemoTarget())
            self._schedule(record)
        else:
            DEMO.give_back(demo_id)
        return True

    # ------------------------------------------------------------------ replay and take back

    def _replay_step(self, demo: Demo) -> None:
        """Show the current step again; an action that already ran is undone first while it is the newest."""
        result = demo.results[demo.index]
        if result is None or not result.ok or result.by_user:
            DEMO.replay_step(demo.id, reverted=False)
            return
        if self._busy or not demo_actions.newest((result.undo,)):
            self.app.push_info_message(_T("Other changes came after it; use Ctrl+Z to step back", GUIDE_TCTX))
            return
        self._busy = True
        override = self._override()

        def undo_and_replay() -> None:
            self._busy = False
            if demo_actions.revert(1, override):
                DEMO.replay_step(demo.id, reverted=True)
        self._schedule(undo_and_replay)

    def _take_back(self, demo: Demo, *, try_it: bool) -> None:
        """Undo the demo's steps, then play it again or hand the same steps to the user."""
        undo = self._undo_steps(demo)
        if self._busy or not demo_actions.newest(undo):
            return
        self._busy = True
        steps, session_id, source = demo.steps, demo.session_id, demo.source
        override = self._override()

        def undo_then() -> None:
            self._busy = False
            if not demo_actions.revert(len(undo), override):
                return
            self._pointers.pop(demo.id, None)
            if not try_it:
                DEMO.restart(demo.id)
                return
            DEMO.close(demo.id)
            self.start_try(session_id, steps, demo.results, source)
        self._schedule(undo_then)

    # ------------------------------------------------------------------ from the conversation

    def _remember(self, demo: Demo) -> None:
        if self.recent.get(demo.source) is demo:
            return
        self.recent.pop(demo.source, None)
        self.recent[demo.source] = demo
        for stale in list(self.recent)[:-8]:
            del self.recent[stale]

    def can_take_back(self, call_id: str) -> bool:
        """A finished demo's steps are still the newest undo steps, so it can play or be tried again."""
        demo = self.recent.get(call_id)
        return demo is not None and not self._busy and demo_actions.newest(self._undo_steps(demo))

    def take_back(self, call_id: str, *, try_it: bool) -> bool:
        """Watch a finished demo again, or try its steps yourself, from its place in the conversation."""
        demo = self.recent.get(call_id)
        if demo is None or not self.can_take_back(call_id):
            return False
        current = DEMO.get(demo.id)
        if current is not None:
            self._take_back(current, try_it=try_it)
            return True
        undo = self._undo_steps(demo)
        self._busy = True
        override = self._override()

        def undo_then() -> None:
            self._busy = False
            if not demo_actions.revert(len(undo), override):
                return
            if try_it:
                self.start_try(demo.session_id, demo.steps, demo.results, demo.source)
            else:
                DEMO.start(demo.session_id, demo.title, demo.steps, source=demo.source, actor=demo.actor,
                           speaker=demo.speaker, speed=demo.speed)
        self._schedule(undo_then)
        return True

    # ------------------------------------------------------------------ try it yourself

    def start_try(self, session_id: str, steps: tuple[DemoStep, ...], results: tuple[StepResult | None, ...],
                  source: str = "") -> None:
        """A hands-on guide with the demo's steps: each says how, and its check completes it.

        Its steps carry the demonstrate call, so what the user did is reported to the model."""
        before = demo_actions.mesh_objects()
        guide_steps = []
        for index, (step, result) in enumerate(zip(steps, results)):
            check = demo_actions.try_check(step, result, before + sum(1 for item in steps[:index] if item.action == "add"))
            message = step_how(step) or step.caption
            target = demo_actions.DemoTarget()
            if step.action in {"modifier", "material", "property"}:
                target = demo_actions.target(step)
            origin = TRY_SOURCE + source if source else ""
            if target.tab:
                guide_steps.append(GuideStep("editor", "PROPERTIES", message[:200], title=step.caption[:24],
                                             tab=target.tab, offer_help=True, check=check, source=origin))
            else:
                guide_steps.append(GuideStep("editor", "VIEW_3D", message[:200], title=step.caption[:24],
                                             offer_help=True, check=check, source=origin))
        guide = PRESENCE.show_guide(session_id, tuple(guide_steps), join=False, hands_on=True)
        if guide is not None:
            self.tries[guide.id] = (session_id, steps)
            for stale in [key for key in self.tries if key != guide.id]:
                del self.tries[stale]

    def show_step(self, guide_id: int, index: int) -> bool:
        """"Show this step" on a try guide: play that one step of the demo."""
        entry = self.tries.get(guide_id)
        if entry is None or not 0 <= index < len(entry[1]):
            return False
        session_id, steps = entry
        demo = DEMO.start(session_id, steps[index].caption, (steps[index],), single=True)
        if demo is None:
            return False
        self._showing = (guide_id, index, demo.id)
        return True

    def _settle_shown(self) -> None:
        """A shown step's demo ended: the guide reads the step's check (or counts a step without one)."""
        if self._showing is None:
            return
        guide_id, index, demo_id = self._showing
        demo = DEMO.get(demo_id)
        if demo is not None and demo.status == "playing":
            return
        self._showing = None
        ok = demo is not None and demo.status == "finished"
        PRESENCE.guide_help_finished(guide_id, index, ok=ok)

    def playing(self) -> bool:
        return any(demo.status == "playing" for demo in DEMO.tracks())

    def crew_on_stage(self) -> CrewState | None:
        """Heroes building at once on stage (Demo on in their conversation) while they work; Esc stops them.
        With Demo off their run is like any other: the composer's or the stage bar's Stop ends it."""
        crew = CREW.current()
        if crew is None or not crew.working:
            return None
        service = self.app.agent_panel.service
        session = service.get_session(crew.session_id)
        return crew if session is not None and session.demo_mode and service.is_running(crew.session_id) else None

    def stop(self) -> bool:
        """Esc: every hero playing stops; heroes building at once on stage stop their work too."""
        stopped = False
        for demo in DEMO.tracks():
            if DEMO.stop(demo.id) and not stopped:
                stopped = True
                self._journal_user(demo, _T("You stopped the demo", GUIDE_TCTX))
        crew = self.crew_on_stage()
        if crew is not None:
            self.app.agent_panel.service.stop(crew.session_id)
            if not stopped:
                JOURNAL.record(crew.session_id, "user", _T("You stopped the demo", GUIDE_TCTX))
            stopped = True
        return stopped

    def close(self) -> None:
        for demo in DEMO.tracks():
            DEMO.stop(demo.id)
        self.restore_editors(now=True)


__all__ = ["DemoPlayer", "blender_label", "hero_color", "step_caption", "step_how"]
