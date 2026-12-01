"""Immutable card vocabulary and adapters; importing this module never executes a card."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping, TYPE_CHECKING

from .definitions import CARDS

if TYPE_CHECKING:
    from ..agent.roles.models import WorkflowPlan

CARD_KINDS = frozenset({"generation", "prompt", "agent", "local", "preset", "workflow", "image_edit"})
_GENERATION_OUTPUTS = {card.id: card.output_kind for card in CARDS}
_GENERATION_ICONS = {
    "preserve_refine": "commands/add_functional_details",
    "accelerated_evolution": "commands/model_primary_forms",
    "freeze_frame": "media/video_frame_range",
    "summon_model": "generation/model",
    "replicate": "tools/image/copy",
    "reference_fusion": "tools/align/pack_grid",
    "subtle_motion": "generation/video",
}


@dataclass(frozen=True)
class CatalogCard:
    id: str
    title: str
    description: str
    kind: str
    action_id: str = ""
    text: str = ""
    icon: str = ""
    art: str = ""
    input_kinds: tuple[str, ...] = ()
    source: str = "builtin"
    translations: Mapping[str, Mapping[str, str]] = field(default_factory=dict, compare=False, hash=False)
    preset: Mapping = field(default_factory=dict, hash=False)
    base_card_id: str = ""
    parameters: Mapping = field(default_factory=dict, hash=False)
    workflow_ref: str = ""

    def __post_init__(self):
        if self.kind not in CARD_KINDS:
            raise ValueError("Unknown catalog card kind")
        if not self.id or not self.title:
            raise ValueError("A card needs an identity and a title")
        if (self.kind == "workflow") != bool(self.workflow_ref):
            raise ValueError("Only multi-step cards can reference a workflow")
        object.__setattr__(self, "input_kinds", tuple(self.input_kinds))
        from .presets import _safe_name, _scalar
        if (not isinstance(self.parameters, Mapping) or len(self.parameters) > 128
                or any(not _safe_name(key) or not _scalar(value) for key, value in self.parameters.items())
                or (self.parameters and self.kind != "generation")):
            raise ValueError("Invalid card default parameters")
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))
        object.__setattr__(self, "translations", MappingProxyType({
            key: MappingProxyType(dict(value)) for key, value in self.translations.items()
        }))
        if self.kind == "preset":
            from .presets import normalize_preset
            data = normalize_preset(self.preset)
            data["parameters"] = MappingProxyType(data["parameters"])
            object.__setattr__(self, "preset", MappingProxyType(data))
        else:
            if self.preset:
                raise ValueError("Only configuration cards can contain a preset")
            object.__setattr__(self, "preset", MappingProxyType({}))

    def localized(self, field: str, locale=None) -> str:
        return _localized(getattr(self, field, ""), self.translations, field, locale)

    @property
    def output_kind(self) -> str:
        if self.kind == "generation":
            return _GENERATION_OUTPUTS.get(self.action_id or self.id, "")
        return {"prompt": "text", "agent": "task", "local": "object", "preset": "configuration",
                "workflow": "task", "image_edit": "image"}[self.kind]


@dataclass(frozen=True)
class CardDeck:
    id: str
    title: str
    card_ids: tuple[str, ...] = ()
    description: str = ""
    source: str = "personal"
    readonly: bool = False

    def __post_init__(self):
        object.__setattr__(self, "card_ids", tuple(self.card_ids))

    def localized(self, field: str, locale=None) -> str:
        return getattr(self, field, "")


def _localized(base, translations, field, locale):
    """Adapt authored content without importing the Agent runtime or Blender."""
    language = str(locale or "en_US").replace("-", "_")
    language = "zh_HANS" if language.lower().startswith("zh") else language
    language = "en_US" if language.lower().startswith("en") else language
    values = translations if isinstance(translations, Mapping) else {}
    return str(values.get(language, {}).get(field) or values.get("en_US", {}).get(field) or base)


def builtin_cards():
    """Keep generation identities intact so their existing execution remains authoritative."""
    generation = tuple(CatalogCard(
        item.id, item.title, item.description, "generation", action_id=item.id,
        icon=_GENERATION_ICONS[item.id],
        art=f"illustrations/cards/{'replicate' if item.id == 'reference_fusion' else item.id}.webp", input_kinds=item.input_kinds,
    ) for item in CARDS)
    return generation + (
        CatalogCard("prompt:anime", "Anime style", "Insert an editable anime style prompt", "prompt",
            text="Anime illustration, clean linework, expressive shapes, coherent cel shading.",
            icon="prompt_optimizer/style"),
        CatalogCard("prompt:cinematic", "Cinematic lighting", "Insert an editable cinematic lighting prompt", "prompt",
            text="Cinematic lighting, intentional key and fill light, clear subject separation, controlled contrast.",
            icon="prompt_optimizer/lighting"),
        CatalogCard("local:add_camera", "Add camera", "Create a camera from the current view", "local",
            action_id="add_camera", icon="prompt/camera"),
        CatalogCard("local:ground_assets", "Place on ground", "Place complete assets on world Z=0 while preserving their shape", "local",
            action_id="ground_assets", icon="tools/align/bottom", input_kinds=("model", "objects"),
            translations={"zh_HANS": {"title": "落到地面", "description": "按完整资产的最低点落到世界地面，保持原有旋转和缩放"}}),
        CatalogCard("image_edit:extract_subject", "Extract subject", "Remove the background and review the result in the image editor", "image_edit",
            action_id="extract_subject", icon="tools/image/remove_background", input_kinds=("image",),
            translations={"zh_HANS": {"title": "提取主体", "description": "去除图片背景，在图像编辑器中审阅透明主体结果"}}),
        CatalogCard("local:apply_scale", "Apply scale", "Apply scale to editable selected objects", "local",
            action_id="apply_scale", icon="navigation/settings", input_kinds=("model", "objects")),
        CatalogCard("local:align_x", "Align X", "Align selected object origins to the active object's world X", "local",
            action_id="align_x", icon="tools/align/center_horizontal", input_kinds=("objects",)),
        CatalogCard("local:arrange_grid", "Arrange in a grid", "Arrange complete assets in a grid while preserving rotation and scale", "local",
            action_id="arrange_grid", icon="tools/align/pack_grid", input_kinds=("model", "image", "video", "objects"),
            translations={"zh_HANS": {"title": "网格整理", "description": "将完整资产排列为网格，保持原有旋转和缩放"}}),
        CatalogCard("local:arrange_row", "Arrange in a row", "Arrange complete assets in a row while preserving rotation and scale", "local",
            action_id="arrange_row", icon="tools/align/pack_horizontal", input_kinds=("model", "image", "video", "objects"),
            translations={"zh_HANS": {"title": "横向整理", "description": "将完整资产横向排列，保持原有旋转和缩放"}}),
        CatalogCard("local:arrange_column", "Arrange in a column", "Arrange complete assets in a column while preserving rotation and scale", "local",
            action_id="arrange_column", icon="tools/align/pack_vertical", input_kinds=("model", "image", "video", "objects"),
            translations={"zh_HANS": {"title": "纵向整理", "description": "将完整资产纵向排列，保持原有旋转和缩放"}}),
    )


def adapt_command_sets(command_sets=(), *, locale=None):
    """Read old commands as references; never mutate role slots or command definitions."""
    cards, decks, seen_cards, seen_decks = [], [], set(), set()
    for command_set in command_sets:
        deck_id = "command-set:" + command_set.id
        if deck_id in seen_decks:
            continue
        ids = []
        for command in command_set.commands:
            qualified = command_set.qualified_id(command)
            card_id = "command:" + qualified
            if card_id in seen_cards:
                continue
            translations = getattr(command, "translations", {})
            # Command authors use name/prompt; cards expose title/text. Keep
            # these aliases so locale changes can redraw a cached card safely.
            card_translations = {language: {
                **values,
                "title": values.get("name", command.name),
                "text": command.compose_text(language),
            } for language, values in translations.items()}
            card_translations.setdefault("en_US", {}).update({
                "title": _localized(command.name, translations, "name", "en_US"),
                "description": _localized(command.description, translations, "description", "en_US"),
                "text": command.compose_text("en_US"),
            })
            cards.append(CatalogCard(card_id,
                _localized(command.name, translations, "name", locale),
                _localized(command.description, translations, "description", locale),
                "agent" if command.mode == "send" else "prompt", action_id=qualified,
                text=command.compose_text(locale), icon=command.icon, source="command",
                translations=card_translations))
            ids.append(card_id)
            seen_cards.add(card_id)
        translations = getattr(command_set, "translations", {})
        decks.append(CardDeck(deck_id,
            _localized(command_set.name, translations, "name", locale), tuple(ids),
            _localized(command_set.description, translations, "description", locale),
            source="command", readonly=True))
        seen_decks.add(deck_id)
    return tuple(cards), tuple(decks)


def adapt_workflows(workflows: Iterable[WorkflowPlan] = (), *, locale: str | None = None) -> tuple[CatalogCard, ...]:
    """Expose durable workflows by stable reference, never as prompt copies.

    The preparation surface resolves the live plan and the task runner freezes
    its stages/team in the persisted job. Catalog reads never create jobs.
    """
    cards: list[CatalogCard] = []
    seen: set[str] = set()
    for workflow in workflows:
        if workflow.id in seen:
            continue
        translations = {language: {
            "title": values.get("name", workflow.name),
            "description": values.get("description", workflow.description),
        } for language, values in workflow.translations.items()}
        translations.setdefault("en_US", {}).update({
            "title": _localized(workflow.name, workflow.translations, "name", "en_US"),
            "description": _localized(workflow.description, workflow.translations, "description", "en_US"),
        })
        cards.append(CatalogCard("workflow:" + workflow.id,
            _localized(workflow.name, workflow.translations, "name", locale),
            _localized(workflow.description, workflow.translations, "description", locale),
            "workflow", icon="navigation/workflows", source="workflow",
            translations=translations, workflow_ref=workflow.id))
        seen.add(workflow.id)
    return tuple(cards)


def build_catalog(command_sets=(), *, workflows=(), locale=None):
    cards = builtin_cards()
    commands, command_decks = adapt_command_sets(command_sets, locale=locale)
    starter = CardDeck("builtin:starter", "Starter deck", tuple(card.id for card in cards),
        "Generation, prompt and local operation cards", source="builtin", readonly=True)
    return cards + commands + adapt_workflows(workflows, locale=locale), (starter,) + command_decks
