"""The scene view of generation placeholders: a box or a board where each generating result will land.

Draws every placeholder of ``core/generation_placeholders.py`` over the viewport: a model's or a splat's box
standing on the ground, a picture's or a clip's upright board facing the world front. Each shows the outline with
corner brackets in the requesting hero's pointer color (the user's own in the accent), the working effect chosen in
Settings (``gui/scene_box_fx.py``: a light sweep by default, or one picked at random per placeholder), a picture's
frame or a clip's sprocket holes and progress line on a board, and a label above with who asked, the name, the stage
and how long it has run (or, in Settings, an estimated percentage), plus a × that closes it. A failed placeholder
turns red; its label offers to remove it.

Each working placeholder stands in the scene as a placeholder object (``gui/generation_proxies.py``) and the drawing
follows it every frame: the user selects, moves, turns and scales it with BAS Transform, snaps, aligns and layers it,
and a click on its label selects it.

A material's placeholder has no object of its own: its box is the bounding box of the scene object the material goes
onto, following that object every frame (a click on its label selects the object). The panel that submitted it
follows its work and applies its result (``core/generation_placeholders.ATTACHED_KINDS``).

On Blender's main thread the view also keeps the tracked placeholders going (``tick``): it keeps the placeholder
objects and the registry together, reads each tracked task's progress and outcome from the generation history and
lands a finished result where its placeholder object stands (``gui/generation_landing.py``), and it publishes the
current view so new placeholders appear in front of it.

Runs on Blender's main thread with the Studio's ImGui frame: projection, drawing, events and landing.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from time import monotonic, time
from typing import TYPE_CHECKING

import bpy
from mathutils import Vector
from slimgui import imgui

from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...logger import logger
from ..agent.project_context import capture_guard
from ..core.generation_placeholders import (LANDED_LINGER, MANUAL_OWNER, PLACEHOLDERS, SPLAT_SIZE, SWITCH, VIEW,
                                            Placeholder, ViewAnchor, aspect_ratio, board_size, bounds_matrix,
                                            elapsed_text, estimated_progress, take_requests, world_corners)
from ...utils.board_mode import is_board_view
from ...utils.transform_drag import transform_drag_running
from ..agent.visibility.demo import DEMO
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..clients.progress_estimator import TaskProgressEstimator
from ..core.retexture_request import is_model_material_result, result_faces_blender_front
from ..core.splat import is_splat_path
from ..gui import effects_policy
from ..gui.display_scale import ui_unit
from ..gui.generation_landing import LandingError, land
from ..gui.generation_proxies import PROXIES, duplicate_mode, flat, next_frame, shows
from ..gui.scene_box_batch import SCENE_FX_GPU, SceneFxBatch, emit as emit_scene_fx, holo_flicker
from ..gui.scene_box_fx import (EffectFrame, draw_effect, draw_effect_strokes, draw_outline, draw_spinner,
                                effect_for, screen_bounds, top_center)
from ..gui.scene_surfaces import scene_label, scene_label_width, surface_visuals
from ..gui.typography import ACTION
from ..gui.window_bounds import get_scene_content_rect
from .demo_player import hero_color

if TYPE_CHECKING:
    from ..panels.app import AIStudio

Point = tuple[float, float]
Rect = tuple[float, float, float, float]

_FAILED = (.973, .443, .443, 1.)
# Many placeholders at once: beyond this many working ones, a small one (under SMALL_SHAPE UI units across) shows its
# outline and progress only, and each row shows one label for all its placeholders ("×N").
CALM_ABOVE = 12
ROW_LABELS_ABOVE = 12
SMALL_SHAPE = 48.
# How often the tracked tasks are read (seconds); results land on the next read after they finish.
_FOLLOW_SECONDS = .5
# How strong the outline is under an effect that draws edges of its own.
_OUTLINE_ALPHA = {"wire": .14, "gather": .3, "holo": .35}
# The stage word on a label, by placeholder stage and kind.
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
_VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv")
_MODEL_EXTENSIONS = (".glb", ".gltf", ".fbx", ".obj", ".blend", ".usdz")


@dataclass(frozen=True)
class _Drawn:
    """One placeholder as drawn this frame: its shape on screen, its label and the label's ×."""

    id: str
    body: Rect
    label: Rect
    close: Rect


def _stage_text(item: Placeholder, now: float) -> str:
    if item.failed:
        return _T("Generation failed · {name}", GUIDE_TCTX).format(name=item.name)
    if item.stage == "placed":
        return _T("Placed · {name}", GUIDE_TCTX).format(name=item.name)
    working = {"image": _T("Picture", GUIDE_TCTX), "video": _T("Video", GUIDE_TCTX),
               "splat": _T("Splat", GUIDE_TCTX), "material": _T("Material", GUIDE_TCTX)}.get(
        item.kind, _T("Modeling", GUIDE_TCTX))
    stage = {"queued": _T("Queued", GUIDE_TCTX), "image": _T("Reference image", GUIDE_TCTX),
             "model": _T("Modeling", GUIDE_TCTX), "running": working, "placing": _T("Placing", GUIDE_TCTX),
             "landing": _T("Placing", GUIDE_TCTX)}.get(item.stage, "")
    # Seconds so far by default (most services report no progress, so a percentage is only an estimate).
    amount = (f"{int(round(item.progress * 100))}%" if SWITCH.progress == "PERCENT" else
              elapsed_text(now - item.started))
    if stage == item.name:
        # A placeholder named after its kind ("Splat") says it once.
        return _T("Generating · {name} {amount}", GUIDE_TCTX).format(name=item.name, amount=amount)
    return _T("Generating · {name} · {stage} {amount}", GUIDE_TCTX).format(name=item.name, stage=stage, amount=amount)


def task_progress(record: StudioHistoryItem) -> float:
    """A running task's progress (0–1): what its service reports, or an estimate from how long it has run."""
    reported = float(record.progress or 0.)
    reported = reported / 100. if reported > 1. else reported
    started = float(record.started_at or 0.)
    estimated = (estimated_progress(time() - started, TaskProgressEstimator.expected_seconds(record.model))
                 if started > 0 else 0.)
    return max(reported, estimated)


def target_of(context: bpy.types.Context, item: Placeholder) -> bpy.types.Object | None:
    """The scene object a material placeholder's result goes onto, while it is in the open scene."""
    scene = context.scene
    return scene.objects.get(item.target) if scene is not None and item.target else None


def _overlaps(bounds: tuple[float, float, float, float], area: tuple[float, float, float, float]) -> bool:
    """Whether two on-screen rectangles (x0, y0, x1, y1) share any point."""
    return bounds[0] <= area[2] and bounds[2] >= area[0] and bounds[1] <= area[3] and bounds[3] >= area[1]


def _inside(rect: Rect, point: Point) -> bool:
    return rect[0] <= point[0] <= rect[0] + rect[2] and rect[1] <= point[1] <= rect[1] + rect[3]


def _result_file(item: StudioHistoryItem, kind: str) -> str:
    """The output of a finished task to land for a placeholder of ``kind``; "" when it has none."""
    for _mime, path in item.outputs:
        lower = str(path).lower()
        if kind == "splat" and is_splat_path(path):
            return str(path)
        if kind == "image" and lower.endswith(_IMAGE_EXTENSIONS):
            return str(path)
        if kind == "video" and lower.endswith(_VIDEO_EXTENSIONS):
            return str(path)
        if kind == "model" and lower.endswith(_MODEL_EXTENSIONS) and not is_splat_path(path):
            return str(path)
    return ""


# A manual generation's placeholder kind by its generation type; others (text, audio) get none.
_KIND_BY_TYPE = {"IMAGE_GENERATION": "image", "VIDEO_GENERATION": "video", "MODEL_GENERATION": "model",
                 "SPLAT_GENERATION": "splat"}
def place_for_tasks(records: list[StudioHistoryItem]) -> None:
    """With the placeholder switch on, a placeholder for each task a generate button just submitted, all in one
    row (their objects line up when the view next ticks). Main thread only."""
    if not SWITCH.enabled or not records:
        return
    kinds = [(record.task_id, _KIND_BY_TYPE.get(str(record.spec.generation_type), ""), dict(record.spec.params))
             for record in records]
    _place([(task_id, kind, params) for task_id, kind, params in reversed(kinds) if kind])


def _place(tasks: list[tuple[str, str, dict]]) -> None:
    """Placeholders for tasks (id, kind, request parameters) submitted together: one row, left to right."""
    tasks = [task for task in tasks if PLACEHOLDERS.of_task(task[0]) is None]
    if not tasks:
        return
    anchor = VIEW.get()
    guard = capture_guard()
    row = "manual-" + tasks[0][0]
    for task_id, kind, params in tasks:
        board = kind in {"image", "video"}
        aspect = aspect_ratio(str(params.get("aspect_ratio", "")), 16. / 9. if kind == "video" else 1.) if board else 1.
        height = board_size(anchor.distance) if board else (SPLAT_SIZE if kind == "splat" else None)
        prompt = " ".join(str(params.get("prompt", "") or "").split())
        name = (prompt[:15].rstrip() + "…" if len(prompt) > 16 else prompt) or _T(
            {"image": "Picture", "video": "Video", "splat": "Splat"}.get(kind, "Model"), GUIDE_TCTX)
        # It faces the world front, as a dropped board does; its object stands in the row (gui/generation_proxies).
        PLACEHOLDERS.track(MANUAL_OWNER, task_id, name, anchor.centre, kind=kind, size=height, aspect=aspect,
                           guard=guard, row=row)


def _provider_front(task_id: str) -> bool:
    """Whether a task's model result faces the provider's front (+X) rather than Blender's: every generated model
    but a texture result made from the user's own scene snapshot."""
    record = StudioHistory.get_instance().find_by_task_id(task_id) if task_id else None
    if record is None:
        return True
    source_task = record.spec.params.get("source_task")
    return not result_faces_blender_front(record.spec.action, source_task if isinstance(source_task, str) else "")


def _model_material_result(task_id: str) -> bool:
    record = StudioHistory.get_instance().find_by_task_id(task_id) if task_id else None
    return record is not None and is_model_material_result(record.spec.action)


class GenerationPlaceholderView:
    """Draws the placeholders where their objects stand, lets the user close them or select their objects from
    their labels, follows their tasks and lands their results."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.drawn: tuple[_Drawn, ...] = ()
        self._labels: list[Rect] = []
        # A finished task's result file and its size at the last read: it lands once the size holds still.
        self._settling: dict[str, tuple[str, int]] = {}
        self._followed = 0.
        # A press on a label: its placeholder's id and whether Shift extends the selection, until the click ends.
        self._label_press: tuple[str, bool] | None = None
        # A row label's × (many placeholders share one label a row) closes the row: placeholder id → row.
        self._row_close: dict[str, str] = {}
        # For checks: the last frame's placeholders by id ("corners", "label", "color", "stage", "effect").
        self.debug_snapshot: dict = {}
        # This frame's view: its perspective matrix (16 numbers, row by row) and half the region's width and height.
        self._projection: tuple[tuple[float, ...], float, float] | None = None

    # ------------------------------------------------------------------ geometry

    def _take_projection(self) -> None:
        """Read the view once a frame: hundreds of placeholders project eight corners each."""
        context = self.app.context
        region, view = context.region, context.region_data
        if region is None or view is None:
            self._projection = None
            return
        self._projection = (tuple(value for row in view.perspective_matrix for value in row),
                            region.width * .5, region.height * .5)

    def _corners(self, item: Placeholder, matrix: tuple[float, ...] | None = None) -> tuple[Point | None, ...]:
        """The placeholder's corners on screen (at ``matrix`` when given), None for one behind the view; as
        ``location_3d_to_region_2d`` projects them, with this frame's matrix."""
        world = world_corners(item, matrix)
        if self._projection is None:
            return tuple(None for _corner in world)
        m, half_width, half_height = self._projection
        to_imgui = self.app.region_to_imgui_position
        points: list[Point | None] = []
        for x, y, z in world:
            w = m[12] * x + m[13] * y + m[14] * z + m[15]
            if w <= 0.:
                points.append(None)
                continue
            points.append(tuple(to_imgui((half_width + half_width * (m[0] * x + m[1] * y + m[2] * z + m[3]) / w,
                                          half_height + half_height * (m[4] * x + m[5] * y + m[6] * z + m[7]) / w))))
        return tuple(points)

    def _attached_corners(self, item: Placeholder) -> tuple[Point | None, ...] | None:
        """A material's box: its object's bounding box, where the object stands now; None when there is nothing to
        draw (the object is gone or hidden)."""
        obj = target_of(self.app.context, item)
        try:
            if obj is None or not obj.visible_get():
                return None
            box = [tuple(corner) for corner in obj.bound_box]
            matrix = bounds_matrix(flat(obj.matrix_world), tuple(min(corner[axis] for corner in box) for axis in range(3)),
                                   tuple(max(corner[axis] for corner in box) for axis in range(3)))
        except (ReferenceError, RuntimeError):
            return None
        return self._corners(item, matrix)

    def _color(self, item: Placeholder) -> tuple[float, float, float, float]:
        if item.failed:
            return _FAILED
        if item.actor:
            return hero_color(DEMO.slot(item.session_id, item.actor))
        return surface_visuals()["accent"]

    # ------------------------------------------------------------------ drawing

    def draw(self) -> None:
        self._publish_view()
        # Placeholder objects are looked up from one walk over the file's objects this frame.
        next_frame()
        items = PLACEHOLDERS.visible()
        if not items:
            self.drawn, self.debug_snapshot = (), {}
            return
        self._take_projection()
        unit = ui_unit(self.app.screen_scale)
        # A box wholly off screen draws nothing (its label still keeps to the edge of the view).
        screen = imgui.get_io().display_size
        reach = 6. * unit
        screen_rect = (-reach, -reach, float(screen[0]) + reach, float(screen[1]) + reach)
        now = monotonic()
        # The effects move at the interface profile's pace (30, 45 or 60 a second), however often the view draws.
        paced = effects_policy.animation_time(now)
        reduced = effects_policy.reduced_motion()
        working = sum(1 for item in items if item.working)
        calm = working > CALM_ABOVE
        # Very many: each row shows one label for all its placeholders ("×N"), on its first placeholder.
        row_sizes: dict[str, int] = {}
        if working > ROW_LABELS_ABOVE:
            for item in items:
                if item.working:
                    row_sizes[item.row] = row_sizes.get(item.row, 0) + 1
        labelled_rows: set[str] = set()
        # The row's label stands over its middle placeholder and names the row by its first one.
        row_heads: dict[str, str] = {}
        if row_sizes:
            members: dict[str, list[Placeholder]] = {}
            for item in items:
                if item.working and item.row in row_sizes:
                    members.setdefault(item.row, []).append(item)
            row_heads = {row: sorted(group, key=lambda value: (value.started, value.index))[len(group) // 2].id
                         for row, group in members.items()}
        choice = effects_policy.placeholder_effect()
        dl = imgui.get_background_draw_list()
        # With the GPU renderer every shape's effect fills go into one batch drawn here, beneath the outlines and
        # labels drawn after it; only the few strokes some effects need stay in ImGui.
        gpu_batch = SceneFxBatch() if SCENE_FX_GPU.ready else None
        if gpu_batch is not None:
            emit_scene_fx(dl, gpu_batch)
        visuals = surface_visuals()
        in_object_mode = self.app.context.mode == "OBJECT"
        drawn: list[_Drawn] = []
        snapshot: dict = {}
        # A row label's × closes its whole row: the placeholder holding the label, by id, and its row.
        self._row_close: dict[str, str] = {}
        # Labels already placed this frame: a label that would cover one moves up above it.
        self._labels: list[Rect] = []
        for order, item in enumerate(items):
            if not PLACEHOLDERS.same_file(item.id):
                # Placed in another file: it shows there once that file is open again.
                continue
            shown_matrix = item.matrix
            if item.attached:
                attached = self._attached_corners(item)
                if attached is None:
                    continue
                corners = attached
            else:
                if item.working:
                    if not PROXIES.visible(item.id):
                        # The user hid its object: the placeholder hides with it.
                        continue
                    # Drawn where its object stands this frame (BAS Transform moves it between ticks).
                    matrix = PROXIES.matrix(item.id)
                    if matrix is not None:
                        shown_matrix = matrix
                    elif in_object_mode:
                        # Its object stands in its row on the next tick; until then there is nothing to draw.
                        continue
                corners = self._corners(item, shown_matrix)
            bounds = screen_bounds(corners)
            if bounds is None:
                continue
            color = self._color(item)
            # A placed result's placeholder fades out over the moment it stays (generation_placeholders.LANDED_LINGER).
            fade = max(0., 1. - (now - item.ended) / LANDED_LINGER) if item.stage == "placed" else 1.
            faded = (color[0], color[1], color[2], color[3] * fade)
            effect = "gather" if item.kind == "splat" and SWITCH.splat_gathers else effect_for(choice, item.id)
            # Among many, a small placeholder keeps its outline and progress, without the moving effect.
            small = calm and max(bounds[2] - bounds[0], bounds[3] - bounds[1]) < SMALL_SHAPE * unit
            frame = EffectFrame(effect, item.progress, paced + order * .37, seed=hash(item.id) & 0xFFFF,
                                still=reduced or small)
            # Its copies show the same effect, at the same moment: one result landing in several places.
            copies = [self._corners(item, flat(copy.matrix_world)) for copy in
                      (PROXIES.copies(item.id) if item.working and not item.attached else ()) if shows(copy)]
            for shape in [corners, *copies]:
                shape_bounds = screen_bounds(shape)
                if shape_bounds is None or not _overlaps(shape_bounds, screen_rect):
                    continue
                if not item.failed and item.stage != "placed" and not small:
                    if gpu_batch is None:
                        draw_effect(dl, shape, faded, frame, unit=unit)
                    else:
                        gpu_batch.add(shape, faded, frame, unit=unit)
                        draw_effect_strokes(dl, shape, faded, frame, unit=unit, flicker=holo_flicker(frame))
                if item.board:
                    self._draw_board_marks(dl, item, shape, faded, unit)
                # The outline stays faint under the effects that draw their own edges (the wire grows over it).
                edge = .75 if item.failed else _OUTLINE_ALPHA.get(effect, .5) if item.working else .5
                draw_outline(dl, shape, faded, unit=unit, edge_alpha=edge)
            for shape in copies:
                self._draw_copy_badge(dl, shape, color, unit, visuals)
            if item.working and row_sizes.get(item.row, 0) > 1:
                if item.row in labelled_rows or item.id != row_heads.get(item.row):
                    # Its row's label is drawn already, on the row's first placeholder.
                    label = close = (0., 0., 0., 0.)
                else:
                    labelled_rows.add(item.row)
                    label, close = self._draw_label(dl, item, corners, color, unit, now, visuals, fade, reduced,
                                                    spots=row_sizes[item.row])
                    self._row_close[item.id] = item.row
            else:
                label, close = self._draw_label(dl, item, corners, color, unit, now, visuals, fade, reduced,
                                                spots=1 + len(copies))
            body = (bounds[0], bounds[1], bounds[2] - bounds[0], bounds[3] - bounds[1])
            drawn.append(_Drawn(item.id, body, label, close))
            snapshot[item.id] = dict(stage=item.stage, progress=round(item.progress, 3), color=color,
                                     label=label, body=body, moved=item.moved, kind=item.kind, effect=effect,
                                     row=item.row, matrix=shown_matrix, copies=len(copies), still=frame.still,
                                     corners=[None if point is None else (round(point[0], 1), round(point[1], 1))
                                              for point in corners])
        self.drawn = tuple(drawn)
        self.debug_snapshot = snapshot
        if any(item.working for item in items) and not reduced:
            # The effect moves: keep the view redrawing while something generates.
            self.app._tag_host_redraw()

    def _draw_board_marks(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                          color: tuple[float, float, float, float], unit: float) -> None:
        """A picture's mountain and sun or a clip's sprocket holes and play mark, and the progress line."""
        if any(point is None for point in corners):
            return
        bottom_left, bottom_right, top_right, top_left = corners

        def at(u: float, v: float) -> Point:
            low = (bottom_left[0] + (bottom_right[0] - bottom_left[0]) * u,
                   bottom_left[1] + (bottom_right[1] - bottom_left[1]) * u)
            high = (top_left[0] + (top_right[0] - top_left[0]) * u, top_left[1] + (top_right[1] - top_left[1]) * u)
            return low[0] + (high[0] - low[0]) * v, low[1] + (high[1] - low[1]) * v

        faint = imgui.get_color_u32((color[0], color[1], color[2], color[3] * .4))
        if item.failed or item.stage == "placed":
            return
        if item.kind == "video":
            holes = max(6, round(item.aspect * 6))
            for index in range(holes):
                for v0, v1 in ((.035, .075), (.925, .965)):
                    u0, u1 = (index + .3) / holes, (index + .62) / holes
                    dl.add_convex_poly_filled((at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)), faint)
            dl.add_convex_poly_filled((at(.45, .4), at(.45, .62), at(.6, .51)), faint)
        else:
            ridge = (at(.2, .3), at(.4, .56), at(.52, .44), at(.66, .62), at(.82, .3))
            dl.add_polyline(ridge, faint, imgui.DrawFlags.NONE, 1.6 * unit)
            sun = at(.72, .76)
            radius = max(2. * unit, abs(at(.72, .82)[1] - sun[1]))
            dl.add_circle(sun, radius, faint, 16, 1.6 * unit)
        line = .15 if item.kind == "video" else .08
        start, end = at(.08, line), at(.92, line)
        done = at(.08 + .84 * max(0., min(1., item.progress)), line)
        dl.add_line(start, end, imgui.get_color_u32((color[0], color[1], color[2], color[3] * .22)), 3. * unit)
        dl.add_line(start, done, imgui.get_color_u32((color[0], color[1], color[2], color[3] * .95)), 3. * unit)

    def _draw_copy_badge(self, dl: imgui.DrawList, corners: tuple[Point | None, ...],
                         color: tuple[float, float, float, float], unit: float, visuals: dict) -> None:
        """A copy's "Copy" badge at its top left corner: the same result lands here too."""
        bounds = screen_bounds(corners)
        if bounds is None:
            return
        text = _T("Copy", GUIDE_TCTX)
        size = ACTION.px
        width = scene_label_width(text, unit=unit, size=size) + 14. * unit
        height = 22. * unit
        x, y = bounds[0] + 6. * unit, bounds[1] + 6. * unit
        dl.add_rect_filled((x, y), (x + width, y + height), imgui.get_color_u32((color[0], color[1], color[2], .9)),
                           height * .5)
        scene_label(dl, (x, y), (x + width, y + height), text, unit=unit, size=size, color=(1., 1., 1., 1.),
                    align=(.5, .5))

    def _draw_label(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                    color: tuple[float, float, float, float], unit: float, now: float, visuals: dict,
                    fade: float, reduced: bool, *, spots: int = 1) -> tuple[Rect, Rect]:
        anchor = top_center(corners) or (screen_bounds(corners) or (0., 0., 0., 0.))[:2]
        text = _stage_text(item, now)
        if spots > 1:
            # It lands in several places: its copies.
            text += f" · ×{spots}"
        who = item.actor_name or (_T("You", GUIDE_TCTX) if not item.actor else "")
        close_text = _T("Remove", GUIDE_TCTX) if item.failed else "×"
        # The label holds an action (×, Remove): decision text, at least ACTION size.
        size = ACTION.px
        who_width = scene_label_width(who, unit=unit, size=size) + 8. * unit if who else 0.
        text_width = scene_label_width(text, unit=unit, size=size)
        close_width = scene_label_width(close_text, unit=unit, size=size) + 12. * unit
        spinner = 0. if item.failed or item.stage == "placed" else 18. * unit
        height = 28. * unit
        width = 12. * unit + spinner + who_width + text_width + 8. * unit + close_width
        x, y = anchor[0] - width * .5, anchor[1] - 10. * unit - height
        # Kept inside the scene's free area, so a placeholder near the side panels keeps its whole label.
        safe = get_scene_content_rect(self.app)
        x = max(safe.x_min + 4. * unit, min(x, safe.x_max - width - 4. * unit))
        y = max(safe.y_min + 4. * unit, min(y, safe.y_max - height - 4. * unit))
        # Placeholders standing close together: a label that would cover another moves up above it (or below,
        # at the top of the view), with a line back to its placeholder.
        start_y = y
        for _attempt in range(8):
            hit = next((rect for rect in self._labels if x < rect[0] + rect[2] and x + width > rect[0]
                        and y < rect[1] + rect[3] + 4. * unit and y + height + 4. * unit > rect[1]), None)
            if hit is None:
                break
            above = hit[1] - height - 6. * unit
            y = above if above >= safe.y_min + 4. * unit else hit[1] + hit[3] + 6. * unit
        self._labels.append((x, y, width, height))
        alpha = fade
        if abs(y - start_y) > 1.:
            tip = (min(max(anchor[0], x + 10. * unit), x + width - 10. * unit), y + height if y < anchor[1] else y)
            dl.add_line(tip, anchor, imgui.get_color_u32((color[0], color[1], color[2], .7 * alpha)), 1.2 * unit)
        plate = visuals["outer"]
        dl.add_rect_filled((x, y), (x + width, y + height),
                           imgui.get_color_u32((plate[0], plate[1], plate[2], .92 * alpha)), 8. * unit)
        dl.add_rect((x, y), (x + width, y + height), imgui.get_color_u32((color[0], color[1], color[2], .9 * alpha)),
                    8. * unit, thickness=1.2 * unit)
        left = x + 10. * unit
        if spinner:
            if reduced:
                dl.add_circle((left + 6. * unit, y + height * .5), 6. * unit,
                              imgui.get_color_u32((color[0], color[1], color[2], alpha)), 16, 2. * unit)
            else:
                draw_spinner(dl, (left + 6. * unit, y + height * .5), 6. * unit, color, now, unit=unit)
            left += spinner
        if who:
            scene_label(dl, (left, y), (left + who_width, y + height), who, unit=unit, size=size,
                        color=(color[0], color[1], color[2], alpha))
            left += who_width
        ink = visuals["text"]
        scene_label(dl, (left, y), (left + text_width + 2. * unit, y + height), text, unit=unit, size=size,
                    color=(ink[0], ink[1], ink[2], ink[3] * alpha))
        close_x = x + width - close_width - 4. * unit
        close = (close_x, y + 3. * unit, close_width, height - 6. * unit)
        hovered = _inside(close, tuple(imgui.get_mouse_pos()))
        if hovered:
            dl.add_rect_filled((close[0], close[1]), (close[0] + close[2], close[1] + close[3]),
                               imgui.get_color_u32((1., 1., 1., .12)), 6. * unit)
        scene_label(dl, (close[0], close[1]), (close[0] + close[2], close[1] + close[3]), close_text, unit=unit,
                    size=size, color=visuals["muted"] if not item.failed else (1., .8, .8, 1.), align=(.5, .5))
        return (x, y, width, height), close

    # ------------------------------------------------------------------ the view new placeholders face

    def _publish_view(self) -> None:
        """Where the view looks, so a placeholder made on a worker thread appears in front of the user."""
        context = self.app.context
        view = context.region_data
        if view is None:
            return
        try:
            rotation = view.view_rotation
            forward = rotation @ Vector((0., 0., -1.))
            right = rotation @ Vector((1., 0., 0.))
            centre = Vector(view.view_location)
            # The view's centre on the ground (the floor at z = 0) when the view looks down onto it.
            if forward.z < -1e-3:
                eye = centre - forward * view.view_distance
                distance = -eye.z / forward.z
                if distance > 0:
                    ground = eye + forward * distance
                    if (ground - centre).length < view.view_distance * 2.:
                        centre = ground
            flat = Vector((right.x, right.y, 0.))
            right = flat.normalized() if flat.length > 1e-6 else Vector((1., 0., 0.))
            board = is_board_view(view)
            # In board mode the row stands on the front plane around the view's centre; in 3D on the ground.
            height = float(centre.z) if board else float(min(centre.z, 0.) if forward.z < 0 else 0.)
            VIEW.set(ViewAnchor((float(centre.x), float(centre.y), height), float(view.view_distance),
                                (float(forward.x), float(forward.y), float(forward.z)),
                                (float(right.x), float(right.y), 0.), board))
        except (AttributeError, ReferenceError, ValueError):
            return

    # ------------------------------------------------------------------ following tasks, landing results

    def tick(self) -> None:
        """On the Studio TIMER: keep the placeholder objects and the registry together, read each tracked task's
        progress and outcome, and land finished results."""
        # The scene's own generation drafts ask for placeholders by task (generation_placeholders.request_for_task).
        _place(list(take_requests()))
        context = self.app.context
        # A drag holds its objects until the release: placeholder objects are removed and results land after it,
        # where the placeholder was dropped.
        dragging = transform_drag_running(context.window_manager)
        if context.mode == "OBJECT":
            next_frame()
            if not dragging:
                try:
                    PROXIES.sync(context, _task_alive)
                except (RuntimeError, ReferenceError, ValueError) as error:
                    logger.warning("The generation placeholder objects could not be kept: %s", error)
        now = monotonic()
        if now - self._followed < _FOLLOW_SECONDS:
            return
        self._followed = now
        tracked = PLACEHOLDERS.tracked()
        if not tracked:
            return
        history = StudioHistory.get_instance()
        for item in tracked:
            if item.waiting_to_land:
                if not dragging:
                    self._land(item)
                continue
            record = history.find_by_task_id(item.task_id)
            if record is None:
                continue
            if record.status == StudioHistoryItem.STATUS_SUCCESS:
                result = _result_file(record, item.kind)
                if not result:
                    # Outputs are written just after the status; a moment later a success without one is final.
                    if item.task_id in self._settling:
                        PLACEHOLDERS.finish(item.task_id, error="The result could not be found")
                        self._settling.pop(item.task_id, None)
                    else:
                        self._settling[item.task_id] = ("", -1)
                    continue
                if not self._settled(item.task_id, result):
                    continue
                PLACEHOLDERS.finish(item.task_id, result=result)
                landed = PLACEHOLDERS.get(item.id)
                if landed is not None and landed.waiting_to_land and not dragging:
                    self._land(landed)
            elif record.status == StudioHistoryItem.STATUS_FAILED:
                PLACEHOLDERS.finish(item.task_id, error=record.error_message or "failed")
            elif record.status == StudioHistoryItem.STATUS_CANCELLED:
                PLACEHOLDERS.finish(item.task_id)
            else:
                PLACEHOLDERS.progress(item.task_id, self._task_progress(record))

    def _settled(self, task_id: str, path: str) -> bool:
        """Whether a result file is complete: it exists and its size held still since the last read."""
        try:
            size = Path(path).stat().st_size
        except OSError:
            return False
        previous = self._settling.get(task_id)
        self._settling[task_id] = (path, size)
        if previous is None or previous != (path, size) or size <= 0:
            return False
        self._settling.pop(task_id, None)
        return True

    @staticmethod
    def _task_progress(record: StudioHistoryItem) -> float:
        return task_progress(record)

    def _land(self, item: Placeholder) -> None:
        context = self.app.context
        if not PLACEHOLDERS.same_file(item.id):
            PLACEHOLDERS.finish(item.task_id, error="Another Blender file was opened, so the result stays in the "
                                                    "generation history")
            return
        if context.mode != "OBJECT":
            # A result lands in Object Mode; it waits while the user edits.
            return
        proxy = PROXIES.find(item.id)
        copies = tuple(PROXIES.copies(item.id))
        if proxy is not None:
            # Where its object stands now: its place, turn, size and board layer.
            item = replace(item, matrix=flat(proxy.matrix_world))
        try:
            with context.temp_override(window=context.window, area=context.area, region=context.region):
                # The same result lands at each copy too: a full copy or an instance, as BAS Transform duplicates.
                objects = land(context, item, proxy, copies, linked=duplicate_mode(context) == "INSTANCE",
                               provider_front=_provider_front(item.task_id),
                               weld=_model_material_result(item.task_id))
        except (LandingError, RuntimeError, OSError, ValueError) as error:
            logger.warning("A generated result could not land in its placeholder: %s", error)
            PLACEHOLDERS.finish(item.task_id, error=str(error))
            return
        PLACEHOLDERS.landed(item.id, objects)
        # The result replaces its placeholder object in one undo step.
        PROXIES.remove(item.id)
        bpy.ops.ed.undo_push(message="Generated result placed")
        self.app._tag_host_redraw()

    # ------------------------------------------------------------------ events

    def handle_event(self, event: bpy.types.Event, *, ui_blocked: bool) -> bool:
        """A press on a placeholder's × closes it; a press on its label selects its object (as a click on the
        object does). The object itself takes BAS Transform's moves, turns and scaling like any object."""
        if event.type == "LEFTMOUSE" and event.value in {"RELEASE", "CLICK"} and self._label_press:
            # The label owns its whole click: Blender's click select would deselect it in the empty view.
            self._select(self._label_press[0], extend=self._label_press[1])
            if event.value == "CLICK":
                self._label_press = None
            return True
        if not self.drawn or event.type != "LEFTMOUSE" or event.value != "PRESS" or ui_blocked:
            return False
        self._label_press = None
        point = self.app.event_imgui_mouse_position(event)
        if point is None:
            return False
        for item in reversed(self.drawn):
            if _inside(item.close, point):
                if transform_drag_running(self.app.context.window_manager):
                    # Its object may be the one being dragged; the × answers once the drag ends.
                    return True
                row = self._row_close.get(item.id)
                closing = ([other.id for other in PLACEHOLDERS.all() if other.working and other.row == row]
                           if row else [item.id])
                for identifier in closing:
                    PLACEHOLDERS.drop(identifier)
                    PROXIES.remove(identifier)
                bpy.ops.ed.undo_push(message="Generation placeholder closed")
                return True
        for item in reversed(self.drawn):
            if _inside(item.label, point):
                self._label_press = (item.id, bool(event.shift))
                self._select(item.id, extend=event.shift)
                return True
        return False

    def _select(self, identifier: str, *, extend: bool) -> None:
        """Select the placeholder's objects, its copies too; the original is the active one. A material's label
        selects the object it goes onto."""
        item = PLACEHOLDERS.get(identifier)
        attached = item is not None and item.attached
        obj = (target_of(self.app.context, item) if item is not None and attached else
               None if attached else PROXIES.find(identifier))
        view_layer = self.app.context.view_layer
        if obj is None or view_layer is None or obj.name not in view_layer.objects:
            return
        objects = [obj, *(copy for copy in (() if attached else PROXIES.copies(identifier))
                          if copy.name in view_layer.objects)]
        if not extend:
            for other in tuple(view_layer.objects.selected):
                if other not in objects:
                    other.select_set(False)
        for each in objects:
            each.select_set(True)
        view_layer.objects.active = obj
        self.app._tag_host_redraw()

    def hit_test(self, point: Point | None) -> bool:
        """Only the labels belong to the overlay: the placeholder itself is an object the view's tools pick."""
        return point is not None and any(_inside(item.label, point) for item in self.drawn)


def _task_alive(task_id: str) -> bool:
    """Whether a saved placeholder object's task still runs or succeeded (its result can still land)."""
    record = StudioHistory.get_instance().find_by_task_id(task_id)
    return record is not None and record.status not in {StudioHistoryItem.STATUS_FAILED,
                                                        StudioHistoryItem.STATUS_CANCELLED}


__all__ = ["GenerationPlaceholderView", "MANUAL_OWNER", "place_for_tasks", "target_of", "task_progress"]
