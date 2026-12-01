"""Generate a square image, make it tile on both axes and derive its PBR maps.

Runs on a worker thread: only the generation service, OpenImageIO and numpy
are touched here. Recording the maps on the history item and building the
Blender material are the caller's job on Blender's main thread.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray
import OpenImageIO as oiio

from . import tiling
from ...logger import logger
from ..core.seamless_texture import LABEL_PARAM, MAP_FILES, SEAMLESS_PARAM, SEAMLESS_TASK_PARAM, texture_label
from ..environment import panorama
from ..environment.pipeline import read_image, write_png
from ..generation import GenerationService, GenerationServiceError, GenerationTaskSnapshot, ImageGenerationRequest

TEXTURE_ASPECT = "1:1"
_TEXTURE_FORMAT = "A seamless tileable texture, a flat square material swatch seen straight on, of:"
_TEXTURE_RULES = (
    "Strict format requirements:\n"
    "- Orthographic top-down view of the surface filling the whole square image, perpendicular to the camera, "
    "with no perspective, no horizon, no vanishing point and no visible object edges.\n"
    "- The image tiles seamlessly: the left edge continues into the right edge and the top edge into the bottom "
    "edge, with every pattern, grain, crack and colour lining up across both seams.\n"
    "- Even, flat, diffuse lighting with no cast shadows, no highlights, no vignette and no lighting gradient, "
    "like a scanned albedo map.\n"
    "- Uniform detail density across the image; no single focal object, no frame, no border, no text, "
    "no watermark, no logo."
)
_REFERENCE_RULE = (
    "{images} attached as reference images. Match their material, colours, pattern and surface detail, but "
    "never their framing, perspective or lighting: the result is still one flat seamless texture as described below."
)
_SEAM_REPAIR_PROMPT = (
    "The flat grey cross in the middle of this texture image, one vertical and one horizontal strip, is missing "
    "content. Paint both strips in so the texture continues naturally across them: match the pattern, grain, "
    "colours, scale and flat lighting on every side. Keep everything outside the strips unchanged and leave no "
    "visible line, border or grey."
)
# Short: the record shows its raw image between the generation finishing and the repair stage starting.
_POLL_SECONDS = .5


def texture_prompt(prompt: str, reference_count: int = 0) -> str:
    """``prompt`` already has its @ mentions expanded to ``Image N`` in upload order."""
    reference = ""
    if reference_count > 0:
        images = "Image 1 is" if reference_count == 1 else f"Images 1-{reference_count} are"
        reference = "\n\n" + _REFERENCE_RULE.format(images=images)
    return f"{_TEXTURE_FORMAT}\n\n{prompt.strip()}{reference}\n\n{_TEXTURE_RULES}"


@dataclass(frozen=True)
class TextureJob:
    prompt: str
    model_name: str
    resolution: str
    ai_seam_repair: bool
    output_dir: Path
    local_upscale: bool = False
    # The model's ratio nearest 1:1 ("Auto" when it lists none); other ratios are resampled to a square.
    aspect_ratio: str = TEXTURE_ASPECT
    reference_images: tuple[str, ...] = ()


@dataclass(frozen=True)
class TextureResult:
    task_id: str
    maps: dict[str, str]


class TextureJobCancelled(Exception):
    pass


def write_gray(path: Path, channel: NDArray[np.float32], *, depth: oiio.TypeDesc = oiio.UINT8) -> None:
    height, width = channel.shape[:2]
    buffer = oiio.ImageBuf(oiio.ImageSpec(width, height, 1, oiio.FLOAT))
    buffer.set_pixels(oiio.ROI(), np.ascontiguousarray(channel.reshape(height, width, 1), dtype=np.float32))
    if not buffer.write(str(path), depth):
        raise GenerationServiceError(f"Cannot write the texture map: {buffer.geterror()}")


def write_rgba(path: Path, image: tiling.FloatImage) -> None:
    height, width = image.shape[:2]
    buffer = oiio.ImageBuf(oiio.ImageSpec(width, height, 4, oiio.FLOAT))
    buffer.set_pixels(oiio.ROI(), np.ascontiguousarray(image, dtype=np.float32))
    if not buffer.write(str(path), oiio.UINT8):
        raise GenerationServiceError(f"Cannot write the texture preview: {buffer.geterror()}")


def write_maps(directory: Path, image: tiling.FloatImage) -> dict[str, str]:
    """Write the colour map, its derived PBR maps and a material-ball preview; returns paths by role."""
    # Broad lighting baked into the generated colour would read as relief and darken a whole side of the
    # material; the albedo and every map derive from the evened-out colour.
    image = tiling.delight(image[..., :3])
    directory.mkdir(parents=True, exist_ok=True)
    paths = {role: directory / name for role, name in MAP_FILES.items()}
    height = tiling.height_map(image)
    normals = tiling.normal_map(height)
    roughness = tiling.roughness_map(image, height)
    occlusion = tiling.occlusion_map(height)
    write_png(paths["base_color"], image)
    write_png(paths["normal"], normals)
    write_gray(paths["height"], height, depth=oiio.UINT16)
    write_gray(paths["roughness"], roughness)
    write_gray(paths["occlusion"], occlusion)
    write_rgba(paths["preview"], tiling.material_ball(image, normals, roughness, occlusion))
    return {role: str(path) for role, path in paths.items()}


class TexturePipeline:
    def __init__(self, service: GenerationService, cancel: threading.Event, report: Callable[[str], None],
                 upscaler: Callable[[tiling.FloatImage], tiling.FloatImage] | None = None) -> None:
        self._service = service
        self._cancel = cancel
        self._report = report
        self._upscaler = upscaler

    def run(self, job: TextureJob) -> TextureResult:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        directory = job.output_dir / f"texture_{stamp}_{time.monotonic_ns() % 1_000_000:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        self._report("Generating texture")
        snapshot = self._service.submit_image(ImageGenerationRequest(
            prompt=texture_prompt(job.prompt, len(job.reference_images)), model_name=job.model_name,
            reference_images=job.reference_images, aspect_ratio=job.aspect_ratio, resolution=job.resolution))
        task_id = snapshot.task_id
        # The history card shows as a material from here on: generating, making its maps, and failed.
        self._service.tag_task(task_id, {SEAMLESS_TASK_PARAM: True})
        generated = self._await_image(snapshot)
        self._service.mark_task_repairing(task_id)
        try:
            image = tiling.to_square(read_image(generated))
            if job.ai_seam_repair:
                image = self._repair_seams(job, image, directory)
            if job.local_upscale and self._upscaler is not None:
                self._check_cancel()
                self._report("Upscaling")
                image = self._upscaler(image)
            self._check_cancel()
            self._report("Writing the texture maps")
            maps = write_maps(directory, tiling.close_seams(image))
        except TextureJobCancelled:
            self._service.fail_task_repair(task_id, "", cancelled=True)
            raise
        except Exception as error:
            # The raw generation is no texture: the record ends failed, still shown as a material.
            self._service.fail_task_repair(task_id, str(error) or type(error).__name__)
            raise
        self._service.finish_task_repair(task_id, maps["base_color"],
                                         {SEAMLESS_PARAM: True, LABEL_PARAM: texture_label(job.prompt)})
        return TextureResult(task_id, maps)

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise TextureJobCancelled()

    def _repair_seams(self, job: TextureJob, image: tiling.FloatImage, directory: Path) -> tiling.FloatImage:
        self._report("Repairing the seams")
        crop_path = directory / "seam_repair_input.png"
        write_png(crop_path, tiling.blank_seams(image))
        repaired_path = self._generate_hidden(ImageGenerationRequest(
            prompt=_SEAM_REPAIR_PROMPT, reference_images=(str(crop_path),), model_name=job.model_name,
            action="generate", aspect_ratio=job.aspect_ratio, resolution=job.resolution))
        repaired = tiling.to_square(read_image(repaired_path))
        repaired = panorama.resize(repaired, image.shape[1], image.shape[0])
        if not tiling.seams_filled(repaired):
            logger.warning("Texture seam repair left the strips unpainted; keeping the local blend")
            return image
        return tiling.merge_seam_repair(image, repaired)

    def _generate_hidden(self, request: ImageGenerationRequest) -> str:
        """An intermediate generation that never shows in a panel and leaves no history record."""
        snapshot = self._service.submit_image(request, show_in_panel=False)
        try:
            return self._await_image(snapshot)
        finally:
            self._service.discard_task(snapshot.task_id)

    def _await_image(self, snapshot: GenerationTaskSnapshot) -> str:
        while not snapshot.is_terminal:
            if self._cancel.wait(_POLL_SECONDS):
                raise TextureJobCancelled()
            snapshot = self._service.get_task(snapshot.task_id)
        if snapshot.status != "success":
            raise GenerationServiceError(snapshot.error_message or f"Generation {snapshot.status}")
        for mime_type, path in snapshot.outputs:
            if mime_type.startswith("image/") or Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                return path
        raise GenerationServiceError("The generation returned no image")
