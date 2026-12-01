"""Worker-safe candidate retargeting with frozen pixels and source identity.

Visual suggestions never identify a new Blender face or material. Image/video
rectangles may recrop the clean full snapshot; model suggestions keep their
original spatial sample. Attachment insertion and ID policy belong to the UI.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp
from typing import TYPE_CHECKING
from uuid import uuid4

from .imaging import MAX_SOURCE_BYTES, create_region_snapshot, source_file_revision
from .models import normalize_local_reference, normalize_local_reference_candidate

if TYPE_CHECKING:
    from ..agent.attachment_inputs import PendingAttachment


_PRESENTATION_KEYS = frozenset(("semantic", "target_candidate", "selected_candidate_id", "label", "label_base",
                               "label_index", "label_origin", "sample_reference"))


def _sample(metadata: dict) -> dict:
    original = metadata.get("sample_reference")
    original = normalize_local_reference(original) if isinstance(original, dict) else {}
    return deepcopy({key: value for key, value in (original or metadata).items()
                     if key not in _PRESENTATION_KEYS and not key.startswith("focus_")})


def material_candidate(metadata: dict) -> dict:
    """Offer only the real material frozen from the originally hit mesh face."""
    reference = _sample(normalize_local_reference(metadata))
    details = reference.get("material_details", {})
    material_id, slot = reference.get("material_id", ""), reference.get("material_slot", -1)
    if (reference.get("source_kind") != "model" or reference.get("kind") not in {"surface", "region", "material"}
            or not reference.get("source_object_id") or not reference.get("anchor")
            or not material_id or type(slot) is not int or slot < 0
            or details.get("material_id") != material_id or details.get("slot_index") != slot):
        return {}
    return dict(id="material:" + material_id, kind="material", source="local", material_id=material_id,
                label=reference.get("material_name", details.get("name", "Material"))[:24],
                description="Material sampled from the hit face", relation="hit", uncertain=False)


def local_reference_candidates(metadata: dict) -> tuple[dict, ...]:
    """Return visual candidates plus one local material observation, if present."""
    reference = normalize_local_reference(metadata)
    candidates, seen = [], set()
    for raw in reference.get("semantic", {}).get("candidates", ()):
        candidate = normalize_local_reference_candidate(raw)
        if not candidate or candidate["kind"] == "material" or candidate["id"].startswith("material:"):
            continue
        if candidate["id"] not in seen:
            candidates.append(candidate)
            seen.add(candidate["id"])
    if material := material_candidate(reference):
        candidates.append(material)
    return tuple(candidates)


def candidate_scope_notice(candidate: dict) -> str:
    """Describe evidence scope independently of model-written candidate text."""
    if candidate.get("kind") == "material":
        return "Material sampled from the hit face"
    if (candidate.get("scope") == "candidate"
            or (not candidate.get("scope") and normalize_local_reference_candidate(candidate).get("rect"))):
        return "Approximate image area; not a segmentation mask"
    if candidate.get("scope") == "context":
        return "Context suggestion only; the original sample and surface anchor are retained"
    return "No precise bounds were provided; the original sample is retained"


def _copy_snapshot(path: str, directory: Path, copies: dict[str, str]) -> str:
    if not path:
        raise ValueError("The original local sample is unavailable; pick it again")
    source = Path(path).resolve()
    if not source.is_file() or source.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("The original local sample is unavailable; pick it again")
    key = str(source)
    if key in copies:
        return copies[key]
    revision = source_file_revision(source)
    target = directory / (uuid4().hex + source.suffix)
    copyfile(source, target)
    if source_file_revision(source) != revision:
        raise ValueError("The frozen local reference evidence changed; capture it again")
    copies[key] = str(target)
    return str(target)


def prepare_candidate_attachment(item: PendingAttachment, candidate: dict, *, output_dir: str = "") -> PendingAttachment:
    """Prepare independent evidence without changing IDs, tokens, UI or Blender.

    Callers apply this value atomically after checking the original attachment
    is still current. Every successful preparation owns a unique directory;
    closing the picker must not remove files referenced by a returned value.
    """
    current = normalize_local_reference(item.local_reference)
    selected = normalize_local_reference_candidate(candidate)
    if not current or not selected or not selected.get("label"):
        raise ValueError("The selected local reference candidate is invalid")
    if candidate.get("rect") is not None and "rect" not in selected:
        raise ValueError("The candidate image area is invalid; choose another candidate")
    base = _sample(current)
    base["preview_path"] = base.get("preview_path") or item.path
    if selected["kind"] == "material":
        actual = material_candidate(current)
        if (not actual or selected.get("source") != "local"
                or selected.get("id") != actual["id"] or selected.get("material_id") != actual["material_id"]):
            raise ValueError("This candidate is not the material sampled from the hit face")
        selected = actual
    elif selected["id"].startswith("material:"):
        raise ValueError("The selected local reference candidate is invalid")
    metadata = deepcopy(base)
    metadata["id"] = current["id"]
    metadata["parent_attachment_id"] = current.get("parent_attachment_id", "")
    metadata["sample_reference"] = deepcopy(base)
    # Pixels and geometry belong to the original sample. Focus ownership and
    # optimistic versions belong to the reference acknowledged by the caller.
    metadata.update({key: value for key, value in current.items() if key.startswith("focus_")})
    if "semantic" in current:
        metadata["semantic"] = deepcopy(current["semantic"])
    metadata["label"] = selected["label"]
    metadata["label_base"] = selected["label"]
    metadata["selected_candidate_id"] = selected["id"]
    recrop = base["source_kind"] in {"image", "video"} and "rect" in selected
    if selected["kind"] == "material":
        metadata["kind"] = "material"
        selected["scope"] = "sample"
    elif base["source_kind"] == "model":
        metadata["kind"] = ("region" if base["kind"] == "region" else "surface") if base.get("anchor") else base["kind"]
        selected["scope"] = "context"
    elif recrop:
        metadata["kind"] = "region"
        selected["scope"] = "candidate"
    else:
        selected["scope"] = "sample" if selected["relation"] == "hit" else "context"
    metadata["target_candidate"] = deepcopy(selected)
    parent = Path(output_dir).resolve() if output_dir else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="infheartos-local-candidate-", dir=parent))
    try:
        if recrop:
            source = base.get("source_snapshot_path", "")
            if not source:
                raise ValueError("This reference has no full image snapshot; pick the region again")
            result = create_region_snapshot(source, str(directory), rect=selected["rect"])
            metadata.update(point=list(result.point), rect=list(result.rect),
                            preview_path=result.preview_path, context_path=result.context_path,
                            evidence_path=result.evidence_path, source_snapshot_path=source)
            # The shared clean full source is immutable. Keep its identity and
            # remove only the duplicate produced in our new output directory.
            Path(result.source_snapshot_path).unlink()
            path = result.path
        else:
            copies: dict[str, str] = {}
            path = _copy_snapshot(base["preview_path"], directory, copies)
            metadata["preview_path"] = path
            for key in ("context_path", "evidence_path"):
                metadata[key] = _copy_snapshot(base.get(key, ""), directory, copies)
        return replace(item, path=path, preview_path=metadata["preview_path"], name=selected["label"],
                       local_reference=normalize_local_reference(metadata), source_locations=deepcopy(item.source_locations))
    except Exception:
        # The directory was created exclusively for this preparation and only
        # these file helpers write into it. Never remove the caller's directory.
        for path in directory.iterdir():
            if path.is_file():
                path.unlink(missing_ok=True)
        directory.rmdir()
        raise
