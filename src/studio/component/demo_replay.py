"""The whole-task replay: a finished task played back in a temporary scene, one pointer per hero.

The task journal (``agent/visibility/journal.py``) holds a task's entries in order. Their snapshots
hold what each step changed (``agent/tools/blender_scene/journal_hooks.py``).

The replay opens a temporary scene in the window, with the user's world and units, and fills it:
- the objects the task did not touch are linked from the user's scene, so they show as they are;
- each touched object is linked, read only, from the snapshot that shows it at the current step
  (``state_at``).
The user's scene and its undo history stay as they are.

Each step plays like a demo step, at 0.5x to 8x:
- the hero's pointer moves with its hand to where the step happened;
- at the click, the key caps or menu path show;
- then the step's change appears.

An entry of the user's shows on the "you" row. The replay bar steps back and forth, pauses, changes the
speed, and goes to a step from its timeline. Clicking a row shows only that hero's steps; the others'
changes still apply at once.

Closing puts the window back on the user's scene and removes the temporary scene and everything it
linked. A run of the Agent, a demo, or the scene going away (undo) closes the replay too. Scene
changes run on the host timer, never while drawing.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import os
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ..agent.roles.localization import active_locale
from ..agent.speaker_identity import display_speaker_name
from ..agent.ui.speaker_avatar import speaker_texture
from ..agent.visibility.actions import render as render_phrase, tool_card_phrase
from ..agent.visibility.demo import DEMO
from ..agent.visibility.journal import JOURNAL, REPLAY_GUARD, USER_ACTOR, JournalStep, state_at, touched_names
from ..gui import agent_marks, guide_motion, hand_motion
from ..gui.app.style_scopes import push_shell_window
from ..gui.components.demo_bar import DemoBarFonts
from ..gui.components.demo_marks import (draw_drag_line, draw_key_caps, draw_mouse, draw_value_chip, key_caps_size,
                                         partial_value)
from ..gui.components.guide_marks import (GuideChipSpec, GuidePointerSpec, draw_guide_chip, draw_guide_pointer,
                                          draw_guide_ripple, guide_chip_size)
from ..gui.components.stage_bar import (StageBarAction, StageBarLabels, StageBarSpec, StageMark, StageRow,
                                        StageRowTone, draw_stage_bar, stage_bar_size)
from .demo_player import blender_label, hero_color
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...logger import logger

if TYPE_CHECKING:
    from ..gui.app.themes.scheme import Color
    from ..panels.app import AIStudio
    from .demo_player import DemoPlayer


Rect = agent_marks.Rect
Point = agent_marks.Point
SPEEDS = (.5, 1., 2., 4., 8.)
SCENE_NAME = "InfHeartOS Replay"
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_COLLAPSE
          | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_BACKGROUND
          | imgui.WindowFlags.NO_SCROLLBAR)
# A step at 1x, in seconds: the hand thinks, moves and clicks; a drag runs; the change shows and holds.
_THINK = .12
_AFTER_CLICK = .45
_DRAG = .9
_HOLD = .8
# The user's entries show this long; a step without a place to point at shows its caption this long.
_USER = 1.4
_CAPTION = 1.
_USER_COLOR = (.965, .796, .184, 1.)
_RIPPLE = .6
_ERRORS = (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError, KeyError, OSError)


@dataclass(frozen=True)
class _Plan:
    """One entry's timeline at 1x from its start: the hand's strokes, its click, when the change shows, its end."""

    index: int
    legs: tuple[guide_motion.Leg, ...]
    goal: Point | None
    end_point: Point | None
    cue: float
    apply: float
    end: float


class TaskReplay:
    def __init__(self, app: AIStudio, player: DemoPlayer) -> None:
        self.app = app
        self.player = player
        self.control_rects: dict[str, tuple[Point, Point]] = {}
        self.debug_snapshot: dict = {}
        self.bar_rect: Rect | None = None
        self.session_id = ""
        self.steps: tuple[JournalStep, ...] = ()
        self.index = 0
        self.clock = 0.
        self.speed = 1.
        self.paused = False
        self.ended = False
        # Only this hero's (actor's) steps play; "" plays everyone's.
        self.only = ""
        # The scene: what is applied (entries done) and wanted, the scenes, and what the replay linked.
        self.applied = -1
        self._wanted = -1
        self._scene = ""
        self._original = ""
        self._open = False
        self._closing = False
        self._libraries: dict[str, str] = {}
        self._shown: dict[str, str] = {}
        self._context: list[str] = []
        # Each hero's pointer, where it rests; the current entry's plan; the last frame's time.
        self._pointers: dict[str, Point] = {}
        self._plan: _Plan | None = None
        self._last = 0.

    # ------------------------------------------------------------------ what can be replayed

    @property
    def active(self) -> bool:
        return self._open or bool(self.steps)

    @staticmethod
    def replayable(session_id: str) -> int:
        """How many changes the session's latest task holds (0: nothing to replay)."""
        if not session_id:
            return 0
        return sum(1 for step in JOURNAL.steps(session_id) if step.kind != "user")

    def start(self, session_id: str) -> str:
        """Open the replay of the session's latest task; returns why it cannot ("" when it opened)."""
        if self.active:
            return ""
        service = self.app.agent_panel.service
        if service.any_running() or any(demo.status == "playing" for demo in DEMO.tracks()):
            return _T("Wait until the Agent is done, then replay", GUIDE_TCTX)
        steps = JOURNAL.steps(session_id)
        if not any(step.kind != "user" for step in steps):
            return _T("Nothing to replay yet", GUIDE_TCTX)
        for demo in DEMO.tracks():
            DEMO.close(demo.id)
        self.session_id, self.steps = session_id, steps
        self.index, self.clock, self.paused, self.ended, self.only = 0, 0., False, False, ""
        self.applied, self._wanted, self._plan, self._pointers = -1, 0, None, {}
        self._schedule(self._open_scene)
        return ""

    # ------------------------------------------------------------------ the scene (host timer)

    def _schedule(self, callback: Callable[[], None]) -> None:
        def run() -> None:
            try:
                callback()
            except Exception:
                logger.exception("A replay callback failed")
            return None
        bpy.app.timers.register(run, first_interval=0.0)

    def _window(self) -> bpy.types.Window | None:
        try:
            return self.app.context.window
        except (AttributeError, ReferenceError, RuntimeError):
            return None

    def _open_scene(self) -> None:
        window = self._window()
        if window is None or not self.steps:
            self._reset()
            return
        original = window.scene
        scene = bpy.data.scenes.new(SCENE_NAME)
        scene.world = original.world
        units, source = scene.unit_settings, original.unit_settings
        units.system, units.scale_length, units.length_unit = source.system, source.scale_length, source.length_unit
        touched = set(touched_names(self.steps))
        view_layer = window.view_layer
        context = []
        for obj in original.objects:
            # The rest of the user's scene shows as it is (what is hidden there stays hidden).
            if obj.name in touched or not obj.visible_get(view_layer=view_layer):
                continue
            scene.collection.objects.link(obj)
            context.append(obj.name)
        self._original, self._scene, self._context, self._open = original.name, scene.name, context, True
        window.scene = scene
        # The Agent's next scene tool or demo puts the user's scene back first.
        REPLAY_GUARD.set(self.close_now)
        self._sync(0)

    def _replay_scene(self) -> bpy.types.Scene | None:
        return bpy.data.scenes.get(self._scene) if self._scene else None

    def _library(self, path: str) -> bpy.types.Library | None:
        """The snapshot linked as a library (once): all its objects, read only."""
        name = self._libraries.get(path)
        library = bpy.data.libraries.get(name) if name else None
        if library is not None:
            return library
        if not path or not os.path.exists(path):
            return None
        try:
            with bpy.data.libraries.load(path, link=True) as (data_from, data_to):
                data_to.objects = list(data_from.objects)
        except _ERRORS:
            logger.exception("A replay snapshot could not be linked")
            return None
        wanted = os.path.normcase(os.path.normpath(path))
        library = next((item for item in bpy.data.libraries
                        if os.path.normcase(os.path.normpath(bpy.path.abspath(item.filepath))) == wanted), None)
        if library is not None:
            self._libraries[path] = library.name
        return library

    def _linked(self, path: str, name: str) -> bpy.types.Object | None:
        library = self._library(path)
        if library is None:
            return None
        return next((obj for obj in bpy.data.objects if obj.library == library and obj.name == name), None)

    def _sync(self, position: int) -> None:
        """The scene as it was once the task's first ``position`` entries were done."""
        scene = self._replay_scene()
        if scene is None:
            return
        want = state_at(self.steps, position)
        for name, path in want.items():
            if self._shown.get(name, "") == path:
                continue
            old = self._shown.pop(name, "")
            if old:
                linked = self._linked(old, name)
                if linked is not None and scene in linked.users_scene:
                    scene.collection.objects.unlink(linked)
            if path:
                linked = self._linked(path, name)
                if linked is not None:
                    scene.collection.objects.link(linked)
                    self._shown[name] = path
        self.applied = position
        # Snapshots nothing shows any more are let go; the next step's stays ready.
        upcoming = {self.steps[position].snapshot} if position < len(self.steps) else set()
        needed = set(self._shown.values()) | upcoming
        for path in [path for path in self._libraries if path not in needed]:
            library = bpy.data.libraries.get(self._libraries.pop(path))
            if library is not None:
                bpy.data.libraries.remove(library)
        if upcoming - {""}:
            self._library(next(iter(upcoming)))

    def close(self) -> None:
        """Back to the user's scene; the temporary scene and what it linked go (on the host timer)."""
        if not self.active or self._closing:
            return
        self._closing = True
        self._schedule(self.close_now)

    def close_now(self) -> None:
        """Back to the user's scene at once (main thread, outside drawing)."""
        try:
            window = self._window()
            scene = self._replay_scene()
            original = bpy.data.scenes.get(self._original) if self._original else None
            if window is not None and original is not None and (scene is None or window.scene == scene):
                window.scene = original
            if scene is not None:
                bpy.data.scenes.remove(scene)
            for name in self._libraries.values():
                library = bpy.data.libraries.get(name)
                if library is not None:
                    bpy.data.libraries.remove(library)
        except _ERRORS:
            logger.exception("The replay could not put the scene back")
        self._reset()

    def _reset(self) -> None:
        REPLAY_GUARD.set(None)
        self.steps, self.session_id, self._open, self._closing = (), "", False, False
        self._scene, self._original, self._libraries, self._shown, self._context = "", "", {}, {}, []
        self._plan, self._pointers, self.applied, self._wanted = None, {}, -1, -1
        self.control_rects, self.debug_snapshot, self.bar_rect = {}, {}, None

    def _alive(self) -> bool:
        """The temporary scene is still there (an undo may have taken it away)."""
        return not self._open or self._replay_scene() is not None

    # ------------------------------------------------------------------ playing

    def _actors(self) -> list[str]:
        """The heroes in the order they first acted, then the user."""
        heroes = list(dict.fromkeys(step.actor for step in self.steps if step.kind != "user"))
        if any(step.kind == "user" for step in self.steps):
            heroes.append(USER_ACTOR)
        return heroes

    def _color(self, actor: str) -> Color:
        if actor == USER_ACTOR:
            return _USER_COLOR
        heroes = [item for item in self._actors() if item != USER_ACTOR]
        return hero_color(heroes.index(actor) if actor in heroes else 0)

    def _speaker(self, actor: str) -> dict:
        return next((step.speaker for step in self.steps if step.actor == actor and step.speaker), {})

    def _name(self, actor: str) -> str:
        if actor == USER_ACTOR:
            return _T("You", GUIDE_TCTX)
        speaker = self._speaker(actor)
        if speaker.get("name"):
            return display_speaker_name(speaker, active_locale())
        island = self.app.__dict__.get("activity_island")
        name = island.actor_for(self.session_id)[0] if island is not None and self.session_id else ""
        return name or _T("Agent")

    def _avatar(self, actor: str) -> int:
        avatar = self._speaker(actor).get("avatar")
        return speaker_texture(avatar) if isinstance(avatar, str) and avatar else speaker_texture("")

    def caption(self, step: JournalStep) -> str:
        """What an entry did, in the user's language."""
        if step.caption:
            return step.caption
        if step.kind == "tool":
            return render_phrase(tool_card_phrase(step.action, step.arguments, ""), _T)
        return step.action

    def _shown_step(self, step: JournalStep) -> bool:
        return not self.only or step.actor == self.only

    def _plan_for(self, index: int, unit: float, reduced: bool, safe: Rect) -> _Plan:
        step = self.steps[index]
        if step.kind == "user":
            return _Plan(index, (), None, None, 0., _USER * .5, _USER)
        outside = (-1e9, -1e9)
        goal = self.player.screen_point(step.target, outside) if step.target is not None else outside
        if goal == outside:
            return _Plan(index, (), None, None, 0., _CAPTION * .5, _CAPTION)
        end_point = self.player.screen_point(step.end, outside) if step.drag and step.end is not None else outside
        end_point = None if end_point == outside else end_point
        origin = self._pointers.get(step.actor) or (safe[0] + safe[2] * .78, safe[1] + safe[3] * .22)
        if reduced:
            legs, cue = (), _THINK
        else:
            feel = hand_motion.hand_feel(str(step.speaker.get("role_id") or ""), step.actor)
            move = hand_motion.plan_move(origin, goal, feel, ("replay", self.session_id, step.index), start=_THINK,
                                         size=24. if step.drag else 40., unit=unit,
                                         avoid=tuple(point for actor, point in self._pointers.items()
                                                     if actor != step.actor))
            legs, cue = move.legs, max(move.ready, _THINK)
        apply = cue + (_DRAG if end_point is not None else _AFTER_CLICK)
        return _Plan(index, legs, goal, end_point, cue, apply, apply + _HOLD)

    def _advance(self, now: float, unit: float, reduced: bool, safe: Rect) -> None:
        """Move the replay's clock and go through the entries; the scene follows on the host timer."""
        dt = max(0., min(.25, now - self._last)) if self._last else 0.
        self._last = now
        if self.ended or self.applied < 0:
            return
        if self.only and not self._shown_step(self.steps[self.index]):
            # Another hero's steps apply at once while only one hero is shown.
            following = next((index for index in range(self.index, len(self.steps))
                              if self._shown_step(self.steps[index])), len(self.steps))
            self._wanted = following
            self._schedule(lambda: self._sync(following))
            if following >= len(self.steps):
                self.index, self.ended, self.paused = len(self.steps) - 1, True, True
                return
            self.index, self.clock, self._plan = following, 0., None
        if self._plan is None or self._plan.index != self.index:
            self._plan = self._plan_for(self.index, unit, reduced, safe)
        if not self.paused:
            self.clock += dt * self.speed
        plan = self._plan
        if self.clock >= plan.apply and self._wanted < self.index + 1:
            self._wanted = self.index + 1
            position = self.index + 1
            self._schedule(lambda: self._sync(position))
        if self.clock >= plan.end and self.applied >= self.index + 1:
            step = self.steps[self.index]
            if plan.goal is not None:
                self._pointers[step.actor] = plan.end_point or plan.goal
            if self.index + 1 >= len(self.steps):
                self.ended, self.paused = True, True
                return
            self.index, self.clock, self._plan = self.index + 1, 0., None

    def seek(self, index: int) -> None:
        """Go to an entry, with the scene as it was just before it."""
        if not self.steps:
            return
        index = max(0, min(len(self.steps) - 1, index))
        self.index, self.clock, self._plan, self.ended = index, 0., None, False
        self._wanted = index
        self._schedule(lambda: self._sync(index))

    def _answer(self, action: StageBarAction, row: str, seek: int) -> None:
        if action is StageBarAction.CLOSE:
            self.close()
        elif action in {StageBarAction.PAUSE, StageBarAction.PLAY}:
            self.paused = action is StageBarAction.PAUSE
        elif action is StageBarAction.SPEED:
            index = SPEEDS.index(self.speed) if self.speed in SPEEDS else 1
            self.speed = SPEEDS[(index + 1) % len(SPEEDS)]
        elif action is StageBarAction.BACK:
            self.seek(self.index - 1 if self.clock < .3 or self.ended else self.index)
            self.paused = False
        elif action is StageBarAction.FORWARD:
            if self.index + 1 < len(self.steps):
                self.seek(self.index + 1)
            else:
                self.seek(self.index)
                self.clock = 1e6
        elif action is StageBarAction.AGAIN:
            self._pointers = {}
            self.seek(0)
            self.paused = False
        elif action is StageBarAction.SEEK and seek >= 0:
            self.seek(seek)
        elif action is StageBarAction.ROW and row:
            self.only = "" if self.only == row else row
            mine = [index for index, step in enumerate(self.steps) if step.actor == self.only]
            if self.only and mine and (self.ended or not any(index >= self.index for index in mine)):
                # That hero's steps are all behind: go back to its first one.
                self.seek(mine[0])
                self.paused = False
            self._plan = None

    # ------------------------------------------------------------------ drawing

    def draw(self, now: float, unit: float, reduced: bool, safe: Rect, dl: imgui.DrawList,
             top: float | None = None) -> bool:
        """Draw the replay; returns whether it is on screen. Its bar sits at ``top`` (under Studio's header),
        so the scene in the middle stays in view."""
        self.control_rects = {}
        if not self.active:
            return False
        if not self._alive() or self.app.agent_panel.service.any_running():
            # Undo took the temporary scene away, or the Agent started working: the user's scene comes back.
            self.close()
            return True
        if self.applied < 0:
            return True
        self._advance(now, unit, reduced, safe)
        plan = self._plan
        current = self.steps[self.index] if self.steps else None
        font = self.app.font_manager.bold_font
        for actor, point in self._pointers.items():
            if current is not None and actor == current.actor and plan is not None and plan.goal is not None and \
                    not self.ended:
                continue
            drift = (0., 0.) if reduced else hand_motion.drift(hand_motion.STEADY, now, ("replay", actor), unit)
            draw_guide_pointer(dl, (point[0] + drift[0], point[1] + drift[1]),
                               GuidePointerSpec(color=self._color(actor), avatar=self._avatar(actor)), font=font,
                               unit=unit)
        snapshot = {}
        if current is not None and plan is not None and not self.ended:
            snapshot = self._draw_step(current, plan, now, unit, reduced, safe, dl)
        self._draw_bar(unit, safe, safe[1] + 8. * unit if top is None else top)
        self.debug_snapshot = dict(snapshot, index=self.index, count=len(self.steps), applied=self.applied,
                                   ended=self.ended, paused=self.paused, speed=self.speed, only=self.only,
                                   scene=self._scene, shown=dict(self._shown), context=len(self._context),
                                   libraries=len(self._libraries), pointers=dict(self._pointers))
        return True

    def _draw_step(self, step: JournalStep, plan: _Plan, now: float, unit: float, reduced: bool, safe: Rect,
                   dl: imgui.DrawList) -> dict:
        font = self.app.font_manager.bold_font
        clock = self.clock
        if step.kind == "user" or plan.goal is None:
            if step.kind == "user" and not self._shown_step(step):
                return {}
            text = (_T("You · {text}", GUIDE_TCTX).format(text=self.caption(step)) if step.kind == "user"
                    else self.caption(step))
            spec = GuideChipSpec(text, color=self._color(step.actor))
            width, height = guide_chip_size(spec, font, unit)
            bar = self.bar_rect or (safe[0], safe[1], safe[2], 40. * unit)
            draw_guide_chip(dl, (bar[0] + (bar[2] - width) * .5, bar[1] + bar[3] + 10. * unit, width, height), spec,
                            font=font, unit=unit)
            return dict(caption=text, actor=step.actor)
        color = self._color(step.actor)
        pointer = guide_motion.path_point(plan.legs, clock) or plan.goal
        if plan.end_point is not None and clock >= plan.cue:
            progress = max(0., min(1., (clock - plan.cue) / _DRAG))
            head = hand_motion.drag_point(plan.goal, plan.end_point, progress, ("replay", step.index), unit)
            draw_drag_line(dl, plan.goal, plan.end_point, progress, unit=unit, color=color, head=head)
            pointer = head
            if step.value:
                eased = guide_motion.minimum_jerk(guide_motion.skew(progress, .42))
                draw_value_chip(dl, (pointer[0], pointer[1] + 34. * unit), partial_value(step.value, eased),
                                font=font, unit=unit, color=color)
            if progress < 1.:
                draw_mouse(dl, (pointer[0] - 20. * unit, pointer[1] + 2. * unit), unit=unit, color=color)
        elif clock >= plan.cue:
            draw_guide_ripple(dl, plan.goal, agent_marks.ripple(plan.cue, clock, duration=_RIPPLE, reduced=reduced),
                              unit=unit, color=color)
        caps = key_caps_size(step.keys, font, unit) if clock >= plan.cue else (0., 0.)
        path = " › ".join(blender_label(word) for word in step.path)
        label = path or self.caption(step)
        chip = GuideChipSpec(label, color=color)
        chip_size = guide_chip_size(chip, font, unit)
        top = pointer[1] - chip_size[1] - 18. * unit - (caps[1] + 6. * unit if caps[1] else 0.)
        left = max(safe[0] + 8. * unit, min(pointer[0] + 14. * unit, safe[0] + safe[2] - chip_size[0] - 8. * unit))
        if caps[1]:
            draw_key_caps(dl, (left, top), step.keys, font=font, unit=unit)
        draw_guide_chip(dl, (left, top + (caps[1] + 6. * unit if caps[1] else 0.), *chip_size), chip, font=font,
                        unit=unit)
        trail = guide_motion.path_trail(plan.legs, clock, unit) if plan.legs else ()
        draw_guide_pointer(dl, pointer, GuidePointerSpec(color=color, avatar=self._avatar(step.actor)), font=font,
                           unit=unit, trail=trail)
        return dict(caption=self.caption(step), actor=step.actor, pointer=pointer, goal=plan.goal,
                    beats=(round(plan.cue, 2), round(plan.apply, 2), round(plan.end, 2)), clock=round(clock, 2))

    def _rows(self) -> tuple[StageRow, ...]:
        rows = []
        current = self.steps[self.index] if self.steps and not self.ended else None
        for actor in self._actors():
            mine = [index for index, step in enumerate(self.steps) if step.actor == actor]
            done = sum(1 for index in mine if index < self.applied)
            last = next((self.steps[index] for index in reversed(mine) if index <= self.index), None)
            text = self.caption(last) if last is not None else ""
            if self.only and actor != self.only:
                tone = StageRowTone.HIDDEN
            elif current is not None and current.actor == actor:
                tone = StageRowTone.USER if actor == USER_ACTOR else StageRowTone.PLAYING
            else:
                tone = StageRowTone.IDLE
            rows.append(StageRow(actor, self._name(actor), text, f"{done} / {len(mine)}",
                                 self._avatar(actor) if actor != USER_ACTOR else 0, self._color(actor), tone))
        return tuple(rows)

    def _draw_bar(self, unit: float, safe: Rect, top: float) -> None:
        count = len(self.steps)
        if self.ended:
            title = _T("Replay done · {count} steps", GUIDE_TCTX).format(count=count)
        else:
            title = _T("Replay · {index}/{count}", GUIDE_TCTX).format(index=self.index + 1, count=count)
        labels = StageBarLabels(_T("Pause", GUIDE_TCTX), _T("Play", GUIDE_TCTX), _T("Speed", GUIDE_TCTX), "",
                                _T("Stop", GUIDE_TCTX), _T("Close", GUIDE_TCTX),
                                _T("Show only these steps; click again for everyone", GUIDE_TCTX),
                                back=_T("Previous step", GUIDE_TCTX), forward=_T("Next step", GUIDE_TCTX),
                                again=_T("Play again", GUIDE_TCTX))
        marks = tuple(StageMark(self._color(step.actor), current=index == self.index and not self.ended,
                                dim=not self._shown_step(step)) for index, step in enumerate(self.steps))
        spec = StageBarSpec(title, self._rows(), labels, paused=self.paused, speed=format(self.speed, "g") + "x",
                            ended=self.ended, replay=True, marks=marks)
        fonts = DemoBarFonts(self.app.font_manager.bold_font, self.app.font_manager.medium_font)
        width, height = stage_bar_size(spec, fonts, unit=unit)
        width = min(max(width, 560. * unit), safe[2] - 24. * unit)
        left = safe[0] + (safe[2] - width) * .5
        self.bar_rect = (left, top, width, height)
        imgui.set_next_window_pos((left, top), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height + 12. * unit), imgui.Cond.ALWAYS)
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0)
        try:
            ident = "##AgentReplay"
            if imgui.begin(ident, False, _FLAGS):
                imgui.set_cursor_screen_pos((left, top))
                result = draw_stage_bar(ident, spec, fonts, (width, height), unit=unit)
                for key, (x, y, w, h) in result.controls.items():
                    self.control_rects["replay:" + key] = ((x, y), (x + w, y + h))
                self._answer(result.action, result.row, result.seek)
            imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()


__all__ = ["SCENE_NAME", "SPEEDS", "TaskReplay"]
