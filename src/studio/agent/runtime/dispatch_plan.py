"""Analyse a task, then split it into shares for heroes working at once ("先分析再指派").

The lead reads the request and a summary of the scene (``dispatch_scene.py``) and asks the model once, read only,
how the work splits. Whatever the task is (create, edit, light, animate, optimise, check, render …), it splits in
one of five shapes, or not at all:

* ``objects``: each share changes its own existing objects (move, recolour, add a modifier, reduce, rename, UV);
* ``parts``: each share makes its own new parts or copies of something (a chair's seat, back, legs; three chairs;
  four posters), its objects named with its own prefix;
* ``aspects``: each share owns one side of the scene (lighting, world, camera, render settings) or a group of
  objects' materials;
* ``time``: each share owns a range of frames (animation keys, render frames);
* ``plan_then_do``: one share decides first (a layout, a palette, a naming rule), then the rest work at once on
  its result;
* ``none``: one hero does it (a question, code, settings, a single render, anything that cannot be split).

``plan_shares`` turns the model's answer into exactly the hero count the user set when the work allows it: a
share that holds several objects is split again, object by object, until there are enough shares; shares that
cannot be split leave the extra heroes out, and the plan says why. Shared things (the world, the render settings,
lights and cameras) belong to one share only. Every share names what it may change: existing objects by their exact
names, new objects by a name prefix of its own (the crew refuses a change to another hero's objects,
``visibility/crew.py``).

Pure Python: it imports nothing of Blender or the add-on, so it is tested on its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import re

SHAPES = ("objects", "parts", "aspects", "time", "plan_then_do", "none")
# A crew never has more heroes than this (squad_plan.MAX_CREW).
MAX_SHARES = 8
# The scene summary names at most this many objects; a larger scene is summarised by collection.
MAX_LISTED_OBJECTS = 160
# Names of things one share owns, whoever else changes the scene (the world, render settings, cameras, lights).
SHARED_ASPECTS = ("world", "render", "camera", "lights")
_NAME_LIMIT = 63


@dataclass(frozen=True)
class SceneObject:
    """One object of the scene as the lead sees it."""

    name: str
    type: str
    collection: str = ""
    selected: bool = False
    # Faces of a mesh (its weight when the work is split by cost); 0 for other objects.
    faces: int = 0
    parent: str = ""


@dataclass(frozen=True)
class SceneSummary:
    """What the lead reads of the scene before it splits the work."""

    objects: tuple[SceneObject, ...] = ()
    frame_start: int = 1
    frame_end: int = 250
    active: str = ""

    @property
    def selected(self) -> tuple[SceneObject, ...]:
        return tuple(obj for obj in self.objects if obj.selected)

    def prompt_text(self) -> str:
        """The summary as the lead's request shows it."""
        listed = self.objects[:MAX_LISTED_OBJECTS]
        lines = [f"Frames {self.frame_start}–{self.frame_end}. Active object: {self.active or 'none'}.",
                 f"Objects ({len(self.objects)}; selected ones are marked *):"]
        for obj in listed:
            extra = [obj.type]
            if obj.collection:
                extra.append("in " + obj.collection)
            if obj.parent:
                extra.append("child of " + obj.parent)
            if obj.faces:
                extra.append(f"{obj.faces} faces")
            lines.append(f"{'*' if obj.selected else '-'} {obj.name} ({', '.join(extra)})")
        if len(self.objects) > len(listed):
            lines.append(f"… and {len(self.objects) - len(listed)} more objects.")
        return "\n".join(lines)


@dataclass(frozen=True)
class Share:
    """One hero's share of the work.

    ``objects`` are existing objects it alone may change (exact names); ``prefix`` names the new objects it makes;
    ``aspects`` are shared sides of the scene it owns (``SHARED_ASPECTS``); ``frames`` a range of frames it owns
    (0, 0 for none). ``phase`` 0 runs first when the plan decides before it does (``plan_then_do``); every other
    share has phase 1.
    """

    label: str
    duty: str
    objects: tuple[str, ...] = ()
    prefix: str = ""
    aspects: tuple[str, ...] = ()
    frames: tuple[int, int] = (0, 0)
    phase: int = 1
    weight: float = 1.

    @property
    def owned(self) -> tuple[str, ...]:
        """What the crew lets this share change: its objects' exact names and its prefix."""
        return tuple(dict.fromkeys((*self.objects, *((self.prefix,) if self.prefix else ()))))


@dataclass(frozen=True)
class DispatchPlan:
    """How the work splits: its shape, the shares in order, and why fewer heroes than asked work (if so)."""

    shape: str
    shares: tuple[Share, ...] = ()
    reason: str = ""
    # The lead's own summary of the split, for the dispatch card.
    summary: str = ""
    # Where the plan came from: "model" (the lead's analysis) or "rules" (the fallback).
    source: str = "model"
    notes: tuple[str, ...] = field(default=())

    @property
    def parallel(self) -> bool:
        return self.shape != "none" and sum(1 for share in self.shares if share.phase == 1) >= 2

    @property
    def planner(self) -> Share | None:
        """The share that decides first in a plan-then-do split."""
        return next((share for share in self.shares if share.phase == 0), None)


class DispatchError(ValueError):
    """The lead's answer could not be read as a plan."""


ANALYSIS_PROMPT = """You are the lead of a team of {heroes} heroes working in Blender at the same time, each in a \
conversation of its own. Before anyone starts, decide how the user's request splits between them.

Pick the shape of the split (whatever the task is):
- objects: each share changes its own EXISTING objects (move, recolour, modifiers, reduce, rename, UV, rig one \
character each). List every object a share may change by its exact name from the scene.
- parts: each share MAKES its own new parts or copies (a chair's seat, back and legs; three chairs; four posters). \
Give each share a short object-name prefix of its own (letters, digits, underscores).
- aspects: each share owns one side of the scene: "world", "render", "camera" or "lights", or the materials of a \
group of existing objects (then list those objects).
- time: each share owns a range of frames [start, end] (animation keys, render frames).
- plan_then_do: one share decides first (a layout, a palette, a naming rule) and the others then work at once from \
its result; mark the deciding share "first": true.
- none: one hero does it all: a question or advice, code, add-on or preference changes, a single render, or \
anything that cannot be split without the heroes getting in each other's way.

Use up to {heroes} shares; use fewer only when the work cannot be split further, and say why in "reason". Never \
give one object, one frame or one aspect to two shares. Shapes can be combined: list the shares of each.

Answer with JSON only, no prose:
{{"shape": "objects|parts|aspects|time|plan_then_do|none", "summary": "one short sentence for the user", \
"reason": "why fewer than {heroes} heroes, or empty", "shares": [{{"label": "short title", "duty": "what this hero \
does, one or two sentences", "objects": ["exact existing names"], "prefix": "NewPrefix", "aspects": ["lights"], \
"frames": [1, 60], "first": false}}]}}

Reply language for label, duty, summary and reason: {language}."""


def analysis_messages(goal: str, scene: SceneSummary, heroes: int, *, chinese: bool) -> list[dict]:
    """The lead's one request: the instructions, then the user's request and the scene."""
    heroes = max(1, min(MAX_SHARES, int(heroes)))
    system = ANALYSIS_PROMPT.format(heroes=heroes, language="Simplified Chinese" if chinese else "English")
    user = f"User request:\n{goal.strip()[:4000]}\n\nScene:\n{scene.prompt_text()}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _json_object(text: str) -> dict:
    """The JSON object in the lead's answer (a fenced block or bare braces)."""
    text = str(text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    candidate = fenced.group(1) if fenced else text[text.find("{"):text.rfind("}") + 1] if "{" in text else ""
    if not candidate:
        raise DispatchError("The lead's answer holds no JSON object")
    try:
        data = json.loads(candidate)
    except ValueError as error:
        raise DispatchError(f"The lead's answer is not valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise DispatchError("The lead's answer is not a JSON object")
    return data


def _text(value: object, limit: int) -> str:
    return " ".join(str(value).split())[:limit] if isinstance(value, (str, int, float)) else ""


def _prefix(value: object) -> str:
    text = re.sub(r"[^\w]+", "_", str(value or ""), flags=re.UNICODE).strip("_")
    return text[:24]


def parse_plan(text: str, scene: SceneSummary) -> DispatchPlan:
    """The lead's answer as a plan, checked against the scene: unknown objects, an object or aspect claimed twice
    and empty shares are dropped (the plan notes them)."""
    data = _json_object(text)
    shape = str(data.get("shape", "")).strip().lower()
    if shape not in SHAPES:
        raise DispatchError(f"Unknown split shape: {shape or 'missing'}")
    known = {obj.name for obj in scene.objects}
    claimed_objects: set[str] = set()
    claimed_aspects: set[str] = set()
    claimed_prefixes: set[str] = set()
    taken_frames: list[tuple[int, int]] = []
    notes: list[str] = []
    shares: list[Share] = []
    raw_shares = data.get("shares")
    for index, raw in enumerate(raw_shares if isinstance(raw_shares, list) else ()):
        if not isinstance(raw, dict):
            continue
        objects = []
        for name in raw.get("objects", ()) if isinstance(raw.get("objects"), list) else ():
            name = str(name)
            if name not in known:
                notes.append(f"unknown object {name!r} left out")
            elif name in claimed_objects:
                notes.append(f"object {name!r} given twice; kept by the first share")
            else:
                objects.append(name)
                claimed_objects.add(name)
        aspects = []
        for aspect in raw.get("aspects", ()) if isinstance(raw.get("aspects"), list) else ():
            aspect = str(aspect).strip().lower()
            if aspect in SHARED_ASPECTS and aspect not in claimed_aspects:
                aspects.append(aspect)
                claimed_aspects.add(aspect)
        prefix = _prefix(raw.get("prefix", ""))
        if prefix and prefix.casefold() in claimed_prefixes:
            prefix = f"{prefix}_{index + 1}"
        if prefix:
            claimed_prefixes.add(prefix.casefold())
        frames = (0, 0)
        raw_frames = raw.get("frames")
        if (isinstance(raw_frames, list) and len(raw_frames) == 2
                and all(isinstance(value, (int, float)) for value in raw_frames)):
            start, end = int(min(raw_frames)), int(max(raw_frames))
            if not any(start <= other_end and other_start <= end for other_start, other_end in taken_frames):
                frames = (start, end)
                taken_frames.append(frames)
            else:
                notes.append(f"frames {start}–{end} overlap another share; left out")
        label = _text(raw.get("label", ""), 40) or f"#{index + 1}"
        duty = _text(raw.get("duty", ""), 600) or label
        if not (objects or prefix or aspects or frames != (0, 0)):
            if shape in {"none", "plan_then_do"} or raw.get("first") is True:
                # A share that only decides or answers owns nothing in the scene.
                pass
            else:
                notes.append(f"share {label!r} owns nothing; left out")
                continue
        phase = 0 if shape == "plan_then_do" and raw.get("first") is True else 1
        weight = float(sum(max(1, obj.faces) for obj in scene.objects if obj.name in objects) or 1)
        shares.append(Share(label, duty, tuple(objects), prefix, tuple(aspects), frames, phase, weight))
    if shape == "plan_then_do" and shares and not any(share.phase == 0 for share in shares):
        shares[0] = replace(shares[0], phase=0)
    return DispatchPlan(shape, tuple(shares), _text(data.get("reason", ""), 300), _text(data.get("summary", ""), 200),
                        "model", tuple(notes))


def _split_share(share: Share, pieces: int) -> list[Share]:
    """A share of several objects split into ``pieces`` shares of whole objects, as even as their weights allow."""
    if pieces <= 1 or len(share.objects) < 2:
        return [share]
    pieces = min(pieces, len(share.objects))
    groups: list[list[str]] = [[] for _ in range(pieces)]
    for index, name in enumerate(share.objects):
        groups[index % pieces].append(name)
    result = []
    for number, names in enumerate(groups, 1):
        label = f"{share.label} {number}" if pieces > 1 else share.label
        result.append(replace(share, label=label, objects=tuple(names),
                              prefix=f"{share.prefix}_{number}" if share.prefix else "",
                              # Only the first piece keeps the share's aspects and frames.
                              aspects=share.aspects if number == 1 else (),
                              frames=share.frames if number == 1 else (0, 0),
                              weight=share.weight / pieces))
    return result


def plan_shares(plan: DispatchPlan, heroes: int, *, chinese: bool) -> DispatchPlan:
    """Fit the plan to ``heroes`` (the hero count the user set; 0 lets the plan decide, up to MAX_SHARES).

    More shares than heroes: the lightest shares are merged in turn. Fewer: the heaviest share of several objects
    is split again, until there are enough shares or none can be split; the reason then says how many work."""
    wanted = MAX_SHARES if heroes <= 0 else max(1, min(MAX_SHARES, int(heroes)))
    if plan.shape == "none" or not plan.shares:
        reason = plan.reason or ("这件事一个人完成更稳" if chinese else "One hero does this")
        return replace(plan, shape="none", shares=plan.shares[:1], reason=reason)
    first = [share for share in plan.shares if share.phase == 0][:1]
    working = [share for share in plan.shares if share.phase == 1]
    seats = wanted - len(first)
    # Too many shares: fold the lightest into its neighbour until they fit.
    while len(working) > max(1, seats):
        working.sort(key=lambda share: share.weight)
        light, other = working[0], working[1]
        merged = Share(f"{other.label}、{light.label}" if chinese else f"{other.label}, {light.label}",
                       f"{other.duty} {light.duty}".strip(), other.objects + light.objects,
                       other.prefix or light.prefix, other.aspects + light.aspects,
                       other.frames if other.frames != (0, 0) else light.frames, 1, other.weight + light.weight)
        working = [merged, *working[2:]]
    # Too few: split the heaviest divisible share again.
    while len(working) < seats:
        divisible = [share for share in working if len(share.objects) >= 2]
        if not divisible:
            break
        heaviest = max(divisible, key=lambda share: share.weight)
        index = working.index(heaviest)
        working[index:index + 1] = _split_share(heaviest, 2)
    shares = tuple(first + working)
    reason = plan.reason
    if heroes > 0 and len(shares) < wanted and not reason:
        reason = (f"这件事只能拆成 {len(shares)} 份，所以 {len(shares)} 人同时做" if chinese else
                  f"The work splits into {len(shares)} shares, so {len(shares)} heroes work at once")
    elif len(shares) >= wanted:
        reason = ""
    return replace(plan, shares=shares, reason=reason)


def rules_plan(goal: str, scene: SceneSummary, heroes: int, *, chinese: bool) -> DispatchPlan:
    """The fallback when the lead cannot analyse (no model, a timeout, an unreadable answer): an edit of several
    objects the request names as "all", "each" or the selection splits object by object; anything else is left
    to the keyword planner (``squad_plan.select_squad``), which this returns as "none"."""
    text = str(goal or "")
    every = re.search(r"所有|全部|每个|每一个|各个|这些|选中|\b(?:all|every|each|selected|these)\b", text, re.I)
    targets = scene.selected if re.search(r"选中|\bselected\b", text, re.I) and scene.selected else tuple(
        obj for obj in scene.objects if obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META", "POINTCLOUD",
                                                    "CURVES", "VOLUME", "EMPTY"} and not obj.parent)
    if not every or len(targets) < 2:
        return DispatchPlan("none", (), "", "", "rules")
    share = Share("物体" if chinese else "Objects", goal.strip()[:600], tuple(obj.name for obj in targets),
                  weight=float(sum(max(1, obj.faces) for obj in targets)))
    return plan_shares(DispatchPlan("objects", (share,), "", "", "rules"), heroes, chinese=chinese)


def share_duty(share: Share, plan: DispatchPlan, *, chinese: bool) -> str:
    """What a hero is told its share is: the duty, what it may change, and what to leave alone."""
    owned = []
    if share.objects:
        names = "、".join(share.objects) if chinese else ", ".join(share.objects)
        owned.append(("只改这些物体：" if chinese else "Change only these objects: ") + names)
    if share.prefix:
        owned.append((f"新建的物体名以 {share.prefix}_ 开头" if chinese else
                      f"Name every object you make so it starts with {share.prefix}_"))
    if share.aspects:
        owned.append(("你负责：" if chinese else "You own: ") + ", ".join(share.aspects))
    if share.frames != (0, 0):
        owned.append((f"只动第 {share.frames[0]}–{share.frames[1]} 帧" if chinese else
                      f"Work only on frames {share.frames[0]}–{share.frames[1]}"))
    if plan.planner is not None and share.phase == 1:
        owned.append(("按领队先定下的方案做（见下方）" if chinese else
                      "Follow the plan the lead decided first (below)"))
    return "；".join([share.duty, *owned]) if chinese else ". ".join([share.duty, *owned])


__all__ = ["ANALYSIS_PROMPT", "DispatchError", "DispatchPlan", "MAX_LISTED_OBJECTS", "MAX_SHARES", "SHAPES",
           "SHARED_ASPECTS", "SceneObject", "SceneSummary", "Share", "analysis_messages", "parse_plan",
           "plan_shares", "rules_plan", "share_duty"]
