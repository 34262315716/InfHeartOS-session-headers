"""Small, offline card vocabulary; no provider discovery or scene mutation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..refinement.eligibility import retained_member, static_structure_reason
if TYPE_CHECKING:
    from ..gui.asset_drag_payload import AssetDragPayload


CARD_KINDS = frozenset({"asset", "action", "enhancement"})


@dataclass(frozen=True)
class CardDefinition:
    id: str
    kind: str
    title: str
    description: str
    input_kinds: tuple[str, ...]
    output_kind: str


PRESERVE_REFINE = CardDefinition(
    "preserve_refine", "action", "Shape-preserving refinement",
    "Refine details while keeping the original shape", ("model",), "model",
)
ACCELERATED_EVOLUTION = CardDefinition(
    "accelerated_evolution", "action", "Creative transformation",
    "Evolve structure and materials while preserving identity", ("model",), "model",
)
FREEZE_FRAME = CardDefinition(
    "freeze_frame", "action", "Freeze frame", "Turn the current video frame into an image", ("video",), "image",
)
SUMMON_MODEL = CardDefinition(
    "summon_model", "action", "Summon a model", "Create a 3D model from the reference image", ("image", "video"), "model",
)
REPLICATE = CardDefinition(
    "replicate", "action", "Same-source replica", "Create a new image from this visual reference", ("image", "video", "model"), "image",
)
SUBTLE_MOTION = CardDefinition(
    "subtle_motion", "action", "Subtle motion", "Bring the image to life with gentle natural motion", ("image",), "video",
)
REFERENCE_FUSION = CardDefinition(
    "reference_fusion", "action", "Fuse references",
    "Combine two to six visual references into one new image", ("image", "video", "model"), "image",
)
CARDS = (PRESERVE_REFINE, ACCELERATED_EVOLUTION, FREEZE_FRAME, SUMMON_MODEL, REPLICATE, SUBTLE_MOTION, REFERENCE_FUSION)
REFINEMENT_CARDS = frozenset({PRESERVE_REFINE.id, ACCELERATED_EVOLUTION.id})
ACCELERATED_PROMPT = (
    "Evolve this one asset into a more developed version. Preserve its recognizable subject identity, "
    "main silhouette, proportions, orientation, visual style and palette. Allow moderate, coherent "
    "improvements to structure, functional parts and materials, including plausible completion of "
    "unfinished details. Do not replace the subject, add separate objects, change the number of subjects, "
    "or create a collage. Produce a clear isolated modeling reference on a neutral background."
)
SUBTLE_MOTION_PROMPT = (
    "Animate the supplied image with gentle, natural movement. Preserve the identity, appearance, "
    "composition and visual style of the subject. Keep the camera stable, use restrained motion "
    "appropriate to the image, and avoid major shape changes, scene cuts, extra subjects, text or logos."
)


def get_card(card_id):
    return next((card for card in CARDS if card.id == card_id), None)


def payload_compatibility_reason(payload: AssetDragPayload, card_id: str) -> str:
    """Validate the complete input contract before accepting a paid task."""
    card = get_card(card_id)
    if card is None:
        return "Unknown action card"
    items = payload.items or (payload,)
    if card_id == REFERENCE_FUSION.id:
        if not 2 <= len(items) <= 6:
            return "Choose two to six separate references to fuse"
        if any(item.group_items or item.media_kind == "group" for item in items):
            return "Choose separate references rather than a resource group"
    elif len(items) != 1 or payload.items or payload.group_items:
        return "This card does not support the selected asset type"
    if any(item.media_kind not in card.input_kinds for item in items):
        return "This card does not support the selected asset type"
    return ""


def object_media_kind(obj):
    """Semantic kind for one visible scene asset; do not mistake boards for models."""
    canvas = getattr(getattr(obj, "blender_ai_studio_property", None), "canvas_type", "NONE")
    if canvas == "VIDEO":
        return "video"
    if canvas in {"IMAGE", "WHITEBOARD"}:
        return "image"
    if getattr(obj, "type", "") == "EMPTY" and getattr(obj, "empty_display_type", "") == "IMAGE":
        return "image" if getattr(obj, "data", None) is not None else ""
    geometry = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
    members = (obj, *getattr(obj, "children_recursive", ()))
    if any(getattr(getattr(item, "blender_ai_studio_property", None), "canvas_type", "NONE") != "NONE"
           for item in members[1:]):
        return ""  # Mixed resource groups are not implicitly combined by these cards.
    return "model" if any(getattr(item, "type", "") in geometry or (
        getattr(item, "type", "") == "EMPTY" and getattr(item, "instance_type", "") == "COLLECTION"
        and getattr(item, "instance_collection", None) is not None) for item in members) else ""


def compatibility_reason(objects, card_id="preserve_refine", *, scene=None):
    """Cheap selection-sampling hint. Execution performs full source validation.

    A root empty with model descendants is one target. Ordinary multiple
    selections are deliberately not silently fused by this first action card.
    """
    values = tuple(objects)
    card = get_card(card_id)
    if card is None:
        return "Unknown action card"
    if card_id == REFERENCE_FUSION.id:
        if not 2 <= len(values) <= 6:
            return "Choose two to six separate references to fuse"
        if scene is not None and any(item.name not in scene.objects for item in values):
            return "The source scene changed; select the asset again"
        return "" if all(object_media_kind(item) in card.input_kinds for item in values) else "This card does not support the selected asset type"
    if len(values) != 1:
        return "Choose one model or model hierarchy for this card"
    root = values[0]
    if card_id not in REFINEMENT_CARDS:
        if scene is not None and getattr(root, "name", "") not in scene.objects:
            return "The source scene changed; select the asset again"
        return "" if object_media_kind(root) in card.input_kinds else "This card does not support the selected asset type"
    if retained_member(root):
        return "Return to the original model before starting another refinement"
    members = tuple(obj for obj in (root, *getattr(root, "children_recursive", ())) if not retained_member(obj))
    has_mesh = False
    for obj in members:
        reason = static_structure_reason(obj, scene)
        if reason:
            return reason
        has_mesh |= getattr(obj, "type", "") == "MESH"
    return "" if has_mesh else "Select at least one static mesh to refine"


def compatible_cards(objects, *, scene=None):
    values = tuple(objects)
    return tuple(card for card in CARDS if not compatibility_reason(values, card.id, scene=scene))
