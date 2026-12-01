"""Explicit local-target capabilities and clean visual-reference handoffs.

Conversation evidence can include annotated context. Image generation receives
the clean sampled crop, while retaining its original source and focus identity.
No capability here implies semantic segmentation or editable mesh parts.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from copy import deepcopy
from typing import TYPE_CHECKING

from .candidates import material_candidate
from .models import normalize_local_reference

if TYPE_CHECKING:
    from ..gui.asset_drag_payload import AssetDragPayload


@dataclass(frozen=True)
class FocusCapabilities:
    visual_reference: bool = False
    frozen_frame: bool = False
    surface_anchor: bool = False
    sampled_material: bool = False
    rectangular_edit: bool = False
    segmentation_mask: bool = False


def focus_capabilities(metadata: dict) -> FocusCapabilities:
    reference = normalize_local_reference(metadata)
    image = bool(reference.get("crop_path"))
    source_kind = reference.get("source_kind")
    return FocusCapabilities(
        visual_reference=image,
        frozen_frame=source_kind == "video" and image,
        surface_anchor=source_kind == "model" and bool(reference.get("anchor")),
        sampled_material=bool(material_candidate(reference)),
        rectangular_edit=source_kind in {"image", "video"}
        and bool(reference.get("source_snapshot_path")) and image,
    )


def visual_reference_payload(payload: AssetDragPayload) -> AssetDragPayload:
    """Preserve a regular payload; adapt a local sample without recapture."""
    if not payload.local_reference:
        return payload
    reference = normalize_local_reference(payload.local_reference)
    if not focus_capabilities(reference).visual_reference:
        raise ValueError("The local reference image is not ready")
    crop = reference["crop_path"]
    return replace(payload, media_kind="image", path=crop, preview_path=crop,
                   source="local_reference", scene_object="", scene_objects=(),
                   model_structure="", video_time=-1.0, video_frame=-1,
                   local_reference=reference)


def focus_card_issue(metadata: dict, *, action_id: str) -> str:
    """Prevent a sampled view from silently becoming a whole-object operation."""
    if not metadata:
        return ""
    if not focus_capabilities(metadata).visual_reference:
        return "The local reference image is not ready"
    if action_id in {"preserve_refine", "accelerated_evolution"}:
        return "This card edits a whole model; a local reference only describes the sampled surface"
    if action_id == "freeze_frame":
        return "This local reference already contains a frozen image"
    return ""


def new_discovery_reference(metadata: dict, *, verified_scene: bool = False) -> dict:
    """A newly adopted candidate must never mutate its parent focus or hit."""
    reference = deepcopy(metadata)
    parent_id = reference.get("focus_id", "")
    for key in ("focus_id", "focus_owner", "focus_revision", "focus_generation", "focus_state",
                "semantic", "sample_reference", "target_candidate", "selected_candidate_id",
                "label", "label_base", "label_index", "label_origin", "crop_path", "preview_path",
                "evidence_path", "context_path"):
        reference.pop(key, None)
    if parent_id:
        reference["focus_parent_id"] = parent_id
    if not verified_scene:
        for key in ("anchor", "source_object_id", "source_object", "source_mesh_id", "mesh_signature",
                    "material_id", "material_name", "material_slot", "material_details",
                    "local_position", "normal", "face_index", "source_file_id", "source_scene_id"):
            reference.pop(key, None)
        # The candidate is measured on a frozen two-dimensional image. Its
        # parent may retain scene provenance, but cannot confer a current hit
        # or ownership in a different Blender file on this new focus.
        reference["kind"] = "point"
    return reference
