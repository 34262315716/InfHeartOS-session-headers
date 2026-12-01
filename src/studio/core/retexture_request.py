"""Requests and standalone credit rates for Tripo retexturing."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import UUID

from .tripo_multiview import VIEW_PARAMETERS

RETEXTURE_ACTION = "retexture"
RETEXTURE_MODEL = "Tripo Texture"
# Tripo maps this alias to v3.5, including fast mode, with delight off by default.
TEXTURE_VERSION = "v3.0-20250812"
DEFAULT_TEXTURE_QUALITY = "standard"
DEFAULT_TEXTURE_ALIGNMENT = "geometry"
TEXTURE_ALIGNMENTS = {
    DEFAULT_TEXTURE_ALIGNMENT: "Geometry first",
    "original_image": "Original image colors first",
}
MAX_MODEL_BYTES = 150_000_000
TEXTURE_VIEWS = tuple(view for view, _ in VIEW_PARAMETERS)
DEFAULT_TEXTURE_IMAGES_FORMAT = "view-key"
TEXTURE_IMAGES_FORMATS = (DEFAULT_TEXTURE_IMAGES_FORMAT, "positional")
TEXTURE_GUIDANCE_SLOTS: dict[str, tuple[str, ...]] = {
    "text": ("style_image",),
    "image": ("image",),
    "images": TEXTURE_VIEWS,
}


@dataclass(frozen=True)
class TextureQuality:
    label: str
    credits: int


TEXTURE_QUALITIES = {
    "fast": TextureQuality("Fast", 10),
    DEFAULT_TEXTURE_QUALITY: TextureQuality("Standard", 10),
    "detailed": TextureQuality("Detailed texture", 20),
    "extreme": TextureQuality("8K Ultra", 30),
}
STANDARD_CREDITS = TEXTURE_QUALITIES[DEFAULT_TEXTURE_QUALITY].credits


def is_model_material_result(action: str) -> bool:
    """A model-material (retexture) result: its GLB splits vertices along the new UV seams and needs welding."""
    return action == RETEXTURE_ACTION


def result_faces_blender_front(action: str, source_task: str) -> bool:
    """A texture result made from our uploaded snapshot keeps the snapshot's Blender facing (front -Y).

    One made from the provider's own original (``source_task``) keeps the provider's facing (+X), like
    any other provider model.
    """
    return action == RETEXTURE_ACTION and not source_task


def validate_texture_quality(quality: str) -> str:
    if not isinstance(quality, str) or quality not in TEXTURE_QUALITIES:
        raise ValueError("Choose a valid texture quality")
    return quality


def validate_texture_alignment(alignment: str) -> str:
    if not isinstance(alignment, str) or alignment not in TEXTURE_ALIGNMENTS:
        raise ValueError("texture_alignment must be original_image or geometry")
    return alignment


def glb_digest(path: Path, *, for_upload: bool = False) -> str:
    if path.suffix.lower() != ".glb" or not path.is_file() or path.stat().st_size < 12:
        raise ValueError("The model is not a valid GLB")
    if for_upload and path.stat().st_size > MAX_MODEL_BYTES:
        raise ValueError("Choose a GLB model up to 150 MB")
    with path.open("rb") as source:
        if source.read(8) != b"glTF\x02\x00\x00\x00":
            raise ValueError("The model is not a valid GLB")
        source.seek(0)
        return hashlib.file_digest(source, "sha256").hexdigest()


@dataclass(frozen=True)
class MaterialTarget:
    document_id: str
    scene_id: str
    object_id: str
    geometry: str
    material: str


@dataclass(frozen=True)
class TextureReference:
    slot: str
    path: str
    label: str
    sha256: str = ""


@dataclass(frozen=True)
class TextureGuidance:
    mode: str = "text"
    prompt: str = ""
    references: tuple[TextureReference, ...] = ()
    images_format: str = DEFAULT_TEXTURE_IMAGES_FORMAT

    def validation_error(self) -> str:
        choices = TEXTURE_GUIDANCE_SLOTS.get(self.mode)
        if choices is None:
            return "Choose a texture guidance mode"
        slots = {reference.slot for reference in self.references}
        if (len(slots) != len(self.references) or not slots.issubset(choices)
                or any(not reference.path.strip() for reference in self.references)
                or (self.mode != "text" and self.prompt.strip())):
            return "Use one texture guidance mode at a time"
        if self.mode == "text":
            if not self.prompt.strip():
                return "Enter a material description"
            if len(self.prompt) > 4000:
                return "Prompt text is too long"
        elif self.mode == "image" and not slots:
            return "Choose a reference image"
        elif self.mode == "images":
            if self.images_format not in TEXTURE_IMAGES_FORMATS:
                return "Choose a valid multiview format"
            if "front" not in slots or len(slots) < 2:
                return "Multiview requires at least two views, including the front view."
        return ""

    @classmethod
    def from_params(cls, params: dict) -> TextureGuidance:
        prompt = params.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("Choose a texture guidance mode")
        if "texture_prompt_mode" not in params:
            # Previous tasks shared one path between image and style_image.
            path = params.get("style_reference", "")
            mode = "text" if prompt.strip() or not path else "image"
            if not path:
                return cls(mode, prompt.strip())
            if not isinstance(path, str):
                raise ValueError("Choose a reference image")
            label = params.get("style_reference_label") or Path(path).name
            return cls(mode, prompt.strip(), (TextureReference(TEXTURE_GUIDANCE_SLOTS[mode][0], path, label),))

        mode = params["texture_prompt_mode"]
        images_format = params.get("texture_images_format", DEFAULT_TEXTURE_IMAGES_FORMAT)
        rows = params.get("texture_references", {})
        if not isinstance(mode, str) or not isinstance(images_format, str) or not isinstance(rows, dict):
            raise ValueError("Choose a texture guidance mode")
        references = []
        for slot, row in rows.items():
            if not isinstance(slot, str) or not isinstance(row, dict) or not isinstance(row.get("path"), str):
                raise ValueError("Choose a reference image")
            path = row["path"]
            label = row.get("label")
            references.append(TextureReference(slot, path, label if isinstance(label, str) and label else Path(path).name))
        return cls(mode, prompt.strip(), tuple(references), images_format)


@dataclass(frozen=True)
class RetextureRequest:
    target: MaterialTarget
    guidance: TextureGuidance
    source_path: str
    source_digest: str
    source_task: str = ""
    target_label: str = ""
    version_number: int = 0
    texture_quality: str = DEFAULT_TEXTURE_QUALITY
    texture_alignment: str = DEFAULT_TEXTURE_ALIGNMENT

    def params(self) -> dict:
        quality = validate_texture_quality(self.texture_quality)
        alignment = validate_texture_alignment(self.texture_alignment)
        if reason := self.guidance.validation_error():
            raise ValueError(reason)
        if self.source_task:
            UUID(self.source_task)
        if not self.source_digest or any(not reference.sha256 for reference in self.guidance.references):
            raise ValueError("Review the model and reference again before generating")
        references = {}
        hashes = {}
        for reference in self.guidance.references:
            path = Path(reference.path).expanduser().resolve().as_posix()
            references[reference.slot] = {"path": path, "label": reference.label}
            hashes[path] = reference.sha256
        params = {"__action": RETEXTURE_ACTION, "prompt": self.guidance.prompt.strip(), "texture_quality": quality,
                  "texture_alignment": alignment,
                  "texture_prompt_mode": self.guidance.mode, "texture_references": references,
                  "source_model": self.source_path, "source_task": self.source_task,
                  "__approved_local_model_sha256": self.source_digest, "__approved_local_asset_sha256": hashes,
                  "material_target": asdict(self.target), "target_label": self.target_label, "source_digest": self.source_digest,
                  "material_version_number": self.version_number}
        if self.guidance.mode == "images":
            params["texture_images_format"] = self.guidance.images_format
        return params
