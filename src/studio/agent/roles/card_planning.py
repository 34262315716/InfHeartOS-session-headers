"""Bounded, offline plans from registered cards, never speculative abilities."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...cards.library import CardLibrary
    from .manager import RoleSystem


MAX_STEPS = 16
_ROUTES = (
    ("local:add_camera", r"(?:(?:以|按|从)当前视角)?(?:创建|添加|新建)(?:一个|一台|一架|个)?(?:相机|摄像机)|(?:add|create) (?:a|one) camera(?: from (?:the )?current view)?"),
    ("local:apply_scale", r"(?:应用|应用所选(?:物体|模型)的?)(?:缩放)|apply (?:the )?scale(?: to (?:the )?selected objects)?"),
    ("local:align_x", r"(?:沿|按)?[xX](?:轴)?对齐(?:所选物体)?|对齐[xX]轴|align (?:the )?(?:selected )?objects (?:on|along) (?:the )?x(?: axis)?"),
    ("local:arrange_grid", r"(?:网格|按网格)排列(?:所选(?:物体|资产))?|arrange (?:the )?(?:selected )?(?:objects|assets) (?:in a grid|as a grid)"),
    ("local:arrange_row", r"(?:横向|水平|成行)排列(?:所选(?:物体|资产))?|arrange (?:the )?(?:selected )?(?:objects|assets) in a row"),
    ("local:arrange_column", r"(?:纵向|垂直|成列)排列(?:所选(?:物体|资产))?|arrange (?:the )?(?:selected )?(?:objects|assets) in a column"),
    ("local:ground_assets", r"(?:将|把)?(?:所选)?(?:物体|资产|模型)?(?:落到地面|放到地面|放到地上)|ground (?:the )?(?:selected )?(?:objects|assets|models)|place (?:the )?(?:selected )?(?:objects|assets|models) on the ground"),
    ("image_edit:extract_subject", r"(?:提取|抽取)(?:图片|图像|照片)?主体|(?:给|为)?(?:图片|图像|照片)?抠图|extract (?:the )?subject(?: from (?:the )?image)?|remove (?:the )?image background"),
    ("freeze_frame", r"(?:提取|截取)(?:当前)?(?:视频)?帧|定格(?:当前)?视频|freeze (?:the )?(?:current )?(?:video )?frame"),
    ("summon_model", r"(?:将|把)?(?:参考图|图片|图像)(?:生成|转为|转成)(?:一个)?(?:三维|3d|3D)?模型|(?:create|generate) (?:a )?(?:3d )?model from (?:the )?(?:reference )?image"),
    ("replicate", r"(?:同源复刻|复刻(?:参考图|图片|图像))|replicate (?:the )?(?:reference )?image"),
    ("reference_fusion", r"(?:融合|合并)(?:这些|所选)?(?:参考|参考图)|fuse (?:the )?(?:selected )?references"),
    ("subtle_motion", r"(?:让|使)(?:图片|图像)(?:轻微)?动起来|make (?:the )?image move"),
    ("preserve_refine", r"(?:保形精炼|保形精修|保形细化)(?:所选)?模型|refine (?:the )?model (?:while )?preserving (?:its )?shape"),
    ("accelerated_evolution", r"(?:加速进化|进化)(?:所选)?模型|evolve (?:the )?(?:selected )?model"),
)
_PATTERNS = tuple((key, re.compile(r"^(?:" + expression + r")$", re.IGNORECASE)) for key, expression in _ROUTES)
_PREFIX = re.compile(r"^(?:(?:请|麻烦)(?:你)?)?(?:帮我|给我|教我|带我)?(?:在(?:当前)?场景(?:中|里))?")
_EN_PREFIX = re.compile(r"^(?:please )?(?:(?:help me|teach me to|guide me to) )?", re.IGNORECASE)
_EXPLICIT = re.compile(r"^(?:card|卡牌)\s*[:：]\s*([a-zA-Z0-9_:/.-]+)$")
_CAPABILITIES = {"local:add_camera": ("camera",), "local:apply_scale": ("modeling",),
                 "local:align_x": ("scene-assembly",), "local:arrange_grid": ("scene-assembly",),
                 "local:arrange_row": ("scene-assembly",), "local:arrange_column": ("scene-assembly",),
                 "local:ground_assets": ("scene-assembly",),
                 "image_edit:extract_subject": ("asset-generation",),
                 "summon_model": ("asset-generation",), "replicate": ("asset-generation",),
                 "reference_fusion": ("asset-generation",), "preserve_refine": ("modeling",),
                 "accelerated_evolution": ("modeling",)}


@dataclass(frozen=True)
class PlannedCardStep:
    id: str
    card_id: str
    title: str
    kind: str
    goal: str = ""
    required_tags: tuple[str, ...] = ()
    input_types: tuple[str, ...] = ()
    output_types: tuple[str, ...] = ()
    workflow_id: str = ""
    workflow_stage_id: str = ""
    confirmation_required: bool = False
    workflow_stage_definition: dict = field(default_factory=dict)


def goal_card_ids(text: str) -> tuple[str, ...]:
    value = str(text or "").strip().rstrip("。！!.")
    value = _EN_PREFIX.sub("", value)
    value = _PREFIX.sub("", value).removesuffix("吧")
    value = re.sub(r" (?:in|to) (?:the )?(?:current )?scene$", "", value, flags=re.IGNORECASE)
    parts = re.split(r"\s*(?:然后|接着|再|，然后|,?\s+then\s+)\s*", value)
    if not parts or len(parts) > MAX_STEPS:
        return ()
    result: list[str] = []
    for part in parts:
        part = part.strip(" ，,")
        explicit = _EXPLICIT.fullmatch(part)
        key = explicit.group(1) if explicit else next((key for key, pattern in _PATTERNS if pattern.fullmatch(part)), "")
        if not key:
            return ()
        result.append(key)
    return tuple(result)


def registered_plan(card_ids: tuple[str, ...], library: CardLibrary, system: RoleSystem) -> tuple[PlannedCardStep, ...]:
    """Expand registered workflows; open stages retain their Agent executor."""
    result: list[PlannedCardStep] = []
    for card_id in card_ids:
        card = library.get_card(card_id)
        if card is None:
            raise ValueError("This card is no longer available")
        if card.kind == "workflow":
            workflow = system.registry.find_workflow(card.workflow_ref)
            if workflow is None:
                raise ValueError("This workflow is no longer available")
            for stage in workflow.stages:
                known = goal_card_ids(stage.goal)
                if len(known) == 1 and library.get_card(known[0]) is not None:
                    item = library.get_card(known[0])
                    result.append(PlannedCardStep(f"step-{len(result)+1}", item.id, stage.name,
                        item.kind, stage.goal, stage.required_tags, stage.input_types, stage.output_types,
                        confirmation_required=stage.confirmation_required))
                else:
                    result.append(PlannedCardStep(f"step-{len(result)+1}", card.id, stage.name, "agent",
                        stage.goal, stage.required_tags, stage.input_types, stage.output_types, workflow.id, stage.id,
                        stage.confirmation_required, stage.to_dict()))
        else:
            result.append(PlannedCardStep(f"step-{len(result)+1}", card.id, card.title, card.kind,
                                         card.description, _CAPABILITIES.get(card.id, ()), tuple(card.input_kinds), (card.output_kind,)))
        if len(result) > MAX_STEPS:
            raise ValueError("Split this workflow into at most sixteen steps")
    if not result:
        raise ValueError("Choose at least one card for the task")
    return tuple(result)


__all__ = ["PlannedCardStep", "goal_card_ids", "registered_plan", "MAX_STEPS"]
