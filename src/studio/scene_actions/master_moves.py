"""The Master Move catalog: what a target offers, its quick tiles, groups, search and favourites.

Pure and offline. The panel owner describes its target with a payload and
the card choices the workspace reports; nothing here reads Blender, files or
providers, so the panel can rebuild its lists whenever the target changes.
Labels and descriptions are msgids; the UI translates them.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from ..cards.recommendations import ACTION_ALIASES
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_leaves, iter_asset_payloads
from .models import SelectionSnapshot
from .suggestions import SuggestionContext, build_suggestions

# Moves the panel runs itself instead of the scene action service.
ASK = "ask"
LOCAL_REFERENCE = "local_reference"
FOCUS = "focus"
# Point clouds' shading switch: one move whose name says where it goes (``utils/point_shading.py``).
SHADE_PRINCIPLED = "shade_principled"
SHADE_EMISSION = "shade_emission"
SHADING_MOVES = frozenset({SHADE_PRINCIPLED, SHADE_EMISSION})
# The four groups of All actions, in order.
GROUPS = (("generate", "Generate"), ("ai", "AI"), ("share", "Share"), ("scene", "Scene"))
QUICK_COUNT = 8


@dataclass(frozen=True)
class MoveSpec:
    """How the panel shows one built-in move; ``quote`` marks moves that ask for a price before generating."""
    label: str
    short: str
    icon: str
    group: str
    description: str
    quote: bool = False
    aliases: tuple[str, ...] = ()


BUILTIN: dict[str, MoveSpec] = {
    "capture_image": MoveSpec("Screenshot", "Screenshot", "material_symbols/photo_camera", "share",
                              "Save the current view as a picture", aliases=("capture", "截图", "截屏", "拍照", "视角")),
    "copy_image": MoveSpec("Copy image", "Copy", "material_symbols/content_copy", "share",
                           "Copy to the clipboard", aliases=("clipboard", "复制", "剪贴板")),
    "export_image": MoveSpec("Export image", "Export", "material_symbols/download", "share",
                             "Choose a folder and save PNG files", aliases=("save", "png", "导出", "保存")),
    "send_reference": MoveSpec("Use as image reference", "Ref image", "commands/create_reference_board", "share",
                               "Open image generation with this as a reference",
                               aliases=("reference", "image", "参考", "图像", "图片")),
    "send_genesis": MoveSpec("Add to chat", "Add to chat", "navigation/roles", "ai",
                             "Attach it to the current conversation", aliases=("agent", "chat", "对话", "附件")),
    ASK: MoveSpec("Ask AI", "Ask AI", "material_symbols/auto_awesome", "ai",
                  "Tell the AI what you want to do with it", aliases=("ai", "advice", "建议", "帮我想想", "分析")),
    "prepare_model": MoveSpec("Convert to 3D", "To 3D", "material_symbols/view_in_ar", "generate",
                              "Open a 3D preparation card", True, ("3d", "model", "mesh", "模型", "立体", "三维")),
    "prepare_video": MoveSpec("Convert to video", "To video", "material_symbols/movie", "generate",
                              "Open a video preparation card", True, ("video", "motion", "视频", "动画")),
    "refine_model": MoveSpec("Refine model", "Refine", "material_symbols/auto_fix_high", "generate",
                             "Keep the shape and add detail", True, ("refine", "detail", "精炼", "重塑", "细节")),
    "retexture": MoveSpec("Regenerate material", "Retexture", "generation/material", "generate",
                          "Generate a new PBR material for this model", True, ("texture", "material", "材质", "重新贴图")),
    "image_to_scene": MoveSpec("Image to scene", "To scene", "material_symbols/hub", "generate",
                               "Build an editable scene from this picture", True, ("scene", "场景", "搭建")),
    "forge": MoveSpec("Forge", "Forge", "tools/align/pack_grid", "generate",
                      "Write your own prompt and reference recipe", True, ("forge", "recipe", "锻造", "配方")),
    LOCAL_REFERENCE: MoveSpec("Local recognition", "Local part", "material_symbols/dropper_eye", "scene",
                              "Click or box part of the object to add it to the chat",
                              aliases=("part", "local", "局部", "部位", "识别")),
    FOCUS: MoveSpec("Focus", "Focus", "material_symbols/my_location", "scene", "Point the view at it",
                    aliases=("frame", "view", "聚焦", "视角", "对准")),
    SHADE_PRINCIPLED: MoveSpec("Principled shading", "Principled", "material_symbols/light_mode", "scene",
                               "Lit by the scene's lights and shadows",
                               aliases=("shading", "material", "principled", "lit", "着色", "原理化", "材质", "受光")),
    SHADE_EMISSION: MoveSpec("Emission shading", "Emission", "material_symbols/light_mode", "scene",
                             "Its own colours, not lit by the scene",
                             aliases=("shading", "material", "emission", "unlit", "着色", "自发光", "材质")),
}

# Quick tiles in their default order for each kind of target; unavailable moves are skipped. A built-in
# whose card is offered (Convert to 3D and Summon a model) stands for that card.
QUICK_DEFAULTS: dict[str, tuple[str, ...]] = {
    "image": ("send_reference", "send_genesis", "copy_image", "export_image", "prepare_model", "prepare_video",
              LOCAL_REFERENCE, FOCUS),
    "video": ("capture_image", "send_reference", "send_genesis", "export_image", "prepare_model", "copy_image",
              LOCAL_REFERENCE, FOCUS),
    "model": ("capture_image", "send_genesis", "send_reference", "retexture", "prepare_video", "refine_model",
              LOCAL_REFERENCE, FOCUS),
    "group": ("capture_image", "send_genesis", "send_reference", "export_image", "prepare_model", "copy_image",
              LOCAL_REFERENCE, FOCUS),
    "multi": ("send_genesis", "send_reference", "export_image", "copy_image", "prepare_model", "capture_image",
              "card:reference_fusion", FOCUS),
    # A point cloud: its shading switch takes the fourth tile; only one of the two is ever offered.
    "splat": ("capture_image", "send_genesis", "send_reference", SHADE_PRINCIPLED, SHADE_EMISSION, "export_image",
              "copy_image", LOCAL_REFERENCE, FOCUS),
}
_KINDS = frozenset(QUICK_DEFAULTS)


@dataclass(frozen=True)
class Move:
    """One move the panel offers for its target, ready to draw and to run by ``id``."""
    id: str
    label: str
    short: str
    icon: str
    group: str
    description: str
    quote: bool = False
    enabled: bool = True
    reason: str = ""
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class CardChoice:
    """A workspace card for the target; ``kind`` is "local", "generation" or "image_edit".

    ``selection_only`` marks a card that is blocked only because the target
    is not the current selection; other blocked cards are not offered.
    """
    id: str
    title: str
    description: str
    icon: str
    kind: str
    enabled: bool = True
    reason: str = ""
    selection_only: bool = False


def target_kind(payload: AssetDragPayload | None) -> str:
    """"image", "video", "model", "splat", "group" or "multi" (several separate inputs); "" without a target."""
    if payload is None:
        return ""
    items = tuple(iter_asset_payloads(payload))
    if len(items) > 1:
        return "multi"
    if not items:
        return ""
    item = items[0]
    if item.media_kind == "group" or item.scene_objects or item.group_items:
        return "group"
    if item.media_kind == "image" and item.source == "camera":
        return "model"
    return item.media_kind if item.media_kind in _KINDS else "group"


def _probe(payload: AssetDragPayload, issue: str) -> SelectionSnapshot:
    """A capture-free snapshot: the suggestion rules read only its payload and issue."""
    return SelectionSnapshot("", payload, 0, "", issue=issue)


def available_moves(payload: AssetDragPayload | None, cards: tuple[CardChoice, ...] = (), *, selected: bool = True,
                    busy: bool = False, shading: str = "") -> tuple[Move, ...]:
    """Every move the target offers, in group order; disabled ones keep their reason.

    ``selected`` says whether the target is the current Blender selection:
    local recognition, focus and scene cards act on the selection, so a
    pinned target that is no longer selected cannot use them. ``shading``
    ("emission" or "principled") is how the target's point clouds shade now:
    the shading move offers the other one.
    """
    if payload is None:
        return ()
    issue = ""
    leaves = tuple(iter_asset_leaves(payload))
    if any(item.source == "reference_virtual" for item in leaves):
        issue = "Save the asset before using this action"
    options = {option.id: option for option in build_suggestions(_probe(payload, issue), SuggestionContext(busy=busy))}
    moves: list[Move] = []

    def add(identifier: str, enabled: bool = True, reason: str = "", *, label: str = "") -> None:
        spec = BUILTIN[identifier]
        moves.append(Move(identifier, label or spec.label, label or spec.short, spec.icon, spec.group,
                          spec.description, spec.quote, enabled, "" if enabled else reason, spec.aliases))

    for identifier in ("prepare_model", "prepare_video", "refine_model", "image_to_scene"):
        option = options.get(identifier)
        if option is not None:
            add(identifier, option.enabled, option.disabled_reason)
    if len(leaves) == 1 and leaves[0].media_kind == "model" and leaves[0].scene_object:
        add("retexture", not busy and not issue, issue or "Finish the current action first")
    reference = options.get("send_reference")
    if reference is not None:
        add("forge", reference.enabled, reference.disabled_reason)
    for identifier in ("send_genesis",):
        option = options.get(identifier)
        if option is not None:
            add(identifier, option.enabled, option.disabled_reason)
    add(ASK, not issue, issue)
    for identifier in ("capture_image", "copy_image", "export_image", "send_reference"):
        option = options.get(identifier)
        if option is not None:
            add(identifier, option.enabled, option.disabled_reason,
                label="Save current frame" if identifier == "capture_image" and target_kind(payload) == "video" else "")
    single = len(tuple(iter_asset_payloads(payload))) == 1 and len(leaves) == 1
    if shading and leaves and all(item.media_kind == "splat" and item.scene_object for item in leaves):
        add(SHADE_EMISSION if shading == "principled" else SHADE_PRINCIPLED, selected and not busy,
            "Select the object to use this" if not selected else "Finish the current action first")
    add(LOCAL_REFERENCE, single and selected,
        "Select the object to use this" if not selected else "Recognize one object at a time")
    add(FOCUS, selected, "Select the object to use this")
    # A card that stands for a built-in is found by the built-in's name and aliases too ("3d" finds Summon a model).
    stands_for = {card: built_in for built_in, card in ACTION_ALIASES.items() if built_in in BUILTIN}
    for card in cards:
        if not card.enabled and not card.selection_only:
            continue
        group = "scene" if card.kind == "local" else "generate"
        identifier = "card:" + card.id
        spec = BUILTIN.get(stands_for.get(identifier, ""))
        aliases = (spec.label, spec.short, *spec.aliases) if spec is not None else ()
        moves.append(Move(identifier, card.title, card.title, card.icon or "material_symbols/auto_awesome",
                          group, card.description, card.kind != "local", card.enabled,
                          "" if card.enabled else card.reason, aliases))
    # A card replaces the built-in it stands for, as in the drop dock.
    offered = {move.id for move in moves}
    moves = [move for move in moves if ACTION_ALIASES.get(move.id) not in offered]
    order = {key: index for index, (key, _title) in enumerate(GROUPS)}
    return tuple(sorted(moves, key=lambda move: order[move.group]))


def grouped(moves: tuple[Move, ...]) -> tuple[tuple[str, str, tuple[Move, ...]], ...]:
    """All actions as (group key, title msgid, moves), skipping empty groups."""
    return tuple((key, title, values) for key, title in GROUPS
                 if (values := tuple(move for move in moves if move.group == key)))


def quick_moves(moves: tuple[Move, ...], kind: str, favorites: tuple[str, ...] | None = None) -> tuple[Move, ...]:
    """Eight quick tiles: the user's favourites for this kind, else the defaults, topped up from the list.

    Moves the target does not offer are skipped, so the tiles never show a
    dead slot; disabled moves keep their place and explain themselves.
    """
    by_id = {move.id: move for move in moves}
    wanted = favorites if favorites is not None else QUICK_DEFAULTS.get(kind, ())
    chosen = [next((value for value in (ACTION_ALIASES.get(identifier, identifier), identifier) if value in by_id), "")
              for identifier in wanted]
    chosen = [identifier for identifier in chosen if identifier]
    if favorites is None:
        chosen += [move.id for move in moves if move.id not in chosen and move.enabled and move.id != ASK]
    return tuple(by_id[identifier] for identifier in dict.fromkeys(chosen))[:QUICK_COUNT]


def search(moves: tuple[Move, ...], query: str, translate=lambda text: text) -> tuple[Move, ...]:
    """Moves whose translated or English name, or one of whose aliases, contains the query (or the reverse)."""
    text = " ".join(query.split()).casefold()
    if not text:
        return ()
    found = []
    for move in moves:
        names = (translate(move.label).casefold(), move.label.casefold(), translate(move.short).casefold())
        if any(text in name for name in names) or any(
                alias and (text in alias.casefold() or alias.casefold() in text) for alias in move.aliases):
            found.append(move)
    return tuple(found)


def read_favorites(raw: str) -> dict[str, tuple[str, ...]]:
    """Each kind's chosen quick tiles from the preference; anything invalid falls back to the defaults."""
    try:
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError, RecursionError):
        return {}
    if not isinstance(data, dict) or data.get("version") != 1:
        return {}
    result = {}
    for kind in _KINDS:
        values = data.get(kind)
        if isinstance(values, list):
            result[kind] = tuple(dict.fromkeys(value for value in values if isinstance(value, str)
                                               and 0 < len(value) <= 160))[:QUICK_COUNT]
    return result


def dump_favorites(favorites: dict[str, tuple[str, ...]]) -> str:
    if not favorites:
        return ""
    data = {"version": 1, **{kind: list(values) for kind, values in sorted(favorites.items()) if kind in _KINDS}}
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def toggle_favorite(favorites: dict[str, tuple[str, ...]], kind: str, move_id: str,
                    shown: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Add a move to the front of this kind's quick tiles, or take it out; ``shown`` are the tiles on screen."""
    current = favorites.get(kind, shown)
    values = (tuple(value for value in current if value != move_id) if move_id in current
              else (move_id, *current)[:QUICK_COUNT])
    return {**favorites, kind: values}


__all__ = ["ASK", "BUILTIN", "CardChoice", "FOCUS", "GROUPS", "LOCAL_REFERENCE", "Move", "MoveSpec",
           "QUICK_COUNT", "QUICK_DEFAULTS", "SHADE_EMISSION", "SHADE_PRINCIPLED", "SHADING_MOVES",
           "available_moves", "dump_favorites", "grouped", "quick_moves", "read_favorites", "search",
           "target_kind", "toggle_favorite"]
