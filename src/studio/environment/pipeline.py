"""Generate a panorama, frame it 2:1, close its wrap seam and write it as an SDR environment image.

Runs on a worker thread: only the generation service, OpenImageIO and numpy
are touched here. Applying the result to the scene world is the caller's job
on Blender's main thread.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import OpenImageIO as oiio

from . import panorama
from ...logger import logger
from ..generation import GenerationService, GenerationServiceError, GenerationTaskSnapshot, ImageGenerationRequest

PANORAMA_ASPECT = "2:1"
# Image models follow the format best when it leads the prompt and its rules close it.
_PANORAMA_FORMAT = (
    "A full spherical 360x180-degree equirectangular panorama (latitude-longitude projection, 2:1 "
    "environment map) of this scene:"
)
_PANORAMA_RULES = (
    "Strict format requirements:\n"
    "- Equirectangular projection only: the image is the whole sphere unwrapped, 360 degrees horizontally "
    "and 180 degrees vertically, seen from a single camera point at eye level in the middle of the scene.\n"
    "- The horizon is a straight horizontal line exactly across the vertical centre of the image.\n"
    "- The top edge is the zenith (straight up, the sky or ceiling) and the bottom edge is the nadir (straight "
    "down, the ground or floor), both stretched across the full width as equirectangular poles are; straight "
    "vertical lines stay vertical and horizontal lines bend into curves away from the horizon.\n"
    "- The left and right edges are the same direction and must continue into each other seamlessly: the sky, "
    "horizon, terrain, lighting and every object crossing the edge line up perfectly.\n"
    "- Even, physically plausible lighting all around, with the light source and sky visible as in a real 360-degree "
    "panorama photo.\n"
    "- Not a normal photo, not a wide-angle or fisheye shot, not a little-planet or tiny-world view, not a "
    "cubemap, no frame, no border, no vignette, no split panels, no text, no watermark, no people or object "
    "close to the camera, no subject in the foreground."
)


# Reference images steer the content only; the panorama format rules still win.
_REFERENCE_RULE = (
    "{images} attached as reference images. Use them as guidance for the scene's subject, materials, colours, "
    "style and lighting, but never copy their framing, camera angle or projection: the result is still one "
    "equirectangular panorama as described below."
)


def _reference_rule(count: int) -> str:
    images = "Image 1 is" if count == 1 else f"Images 1-{count} are"
    return _REFERENCE_RULE.format(images=images)


def panorama_prompt(prompt: str, reference_count: int = 0) -> str:
    """``prompt`` already has its @ mentions expanded to ``Image N`` in upload order."""
    reference = f"\n\n{_reference_rule(reference_count)}" if reference_count > 0 else ""
    return f"{_PANORAMA_FORMAT}\n\n{prompt.strip()}{reference}\n\n{_PANORAMA_RULES}"


_SEAM_REPAIR_PROMPT = (
    "The flat grey vertical strip in the centre of this image is missing content. Paint it in so the scene "
    "continues naturally and seamlessly from the left side to the right side: match the horizon line, the sky, "
    "the clouds, the ground or water texture, the lighting and the perspective on both sides. Keep everything "
    "outside the strip unchanged and leave no visible line, border or grey."
)
_POLL_SECONDS = 2.0


@dataclass(frozen=True)
class EnvironmentJob:
    prompt: str
    model_name: str
    resolution: str
    ai_seam_repair: bool
    output_dir: Path
    local_upscale: bool = False
    # The model's ratio nearest 2:1 ("Auto" when it lists none); other ratios are stretched to 2:1.
    aspect_ratio: str = PANORAMA_ASPECT
    # The model's ratio nearest the square seam crop; the repair is resampled back to the crop.
    seam_aspect_ratio: str = "1:1"
    # Uploaded in order as Image 1..N of the panorama request; the seam repair never sees them.
    reference_images: tuple[str, ...] = ()


class EnvironmentJobCancelled(Exception):
    pass


def read_image(path: str) -> panorama.FloatImage:
    """Display-referred RGB in ``[0, 1]`` from any format OpenImageIO reads."""
    buffer = oiio.ImageBuf(path)
    if not buffer.read(force=True):
        raise GenerationServiceError(f"Cannot read the generated image: {buffer.geterror()}")
    pixels = np.asarray(buffer.get_pixels(oiio.FLOAT), dtype=np.float32)
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    if pixels.shape[2] < 3:
        pixels = np.repeat(pixels[..., :1], 3, axis=2)
    return np.clip(np.ascontiguousarray(pixels[..., :3]), 0.0, 1.0)


def write_png(path: Path, image: panorama.FloatImage) -> None:
    height, width = image.shape[:2]
    buffer = oiio.ImageBuf(oiio.ImageSpec(width, height, 3, oiio.FLOAT))
    buffer.set_pixels(oiio.ROI(), np.ascontiguousarray(image, dtype=np.float32))
    if not buffer.write(str(path), oiio.UINT8):
        raise GenerationServiceError(f"Cannot write the panorama image: {buffer.geterror()}")


def close_seam(image: panorama.FloatImage) -> panorama.FloatImage:
    """Local, free seam and pole cleanup applied to every panorama."""
    return panorama.soften_poles(panorama.dissolve_wrap_step(panorama.blend_wrap(image)))


class EnvironmentPipeline:
    def __init__(self, service: GenerationService, cancel: threading.Event,
                 report: Callable[[str], None],
                 upscaler: Callable[[panorama.FloatImage], panorama.FloatImage] | None = None) -> None:
        self._service = service
        self._cancel = cancel
        self._report = report
        self._upscaler = upscaler

    def run(self, job: EnvironmentJob) -> Path:
        # Nanoseconds keep same-second runs of one batch from overwriting each other.
        stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
        job.output_dir.mkdir(parents=True, exist_ok=True)
        self._report("Generating panorama")
        snapshot = self._service.submit_image(ImageGenerationRequest(
            prompt=panorama_prompt(job.prompt, len(job.reference_images)), model_name=job.model_name,
            reference_images=job.reference_images, aspect_ratio=job.aspect_ratio, resolution=job.resolution))
        image = panorama.to_panorama_frame(read_image(self._await_image(snapshot)))
        if job.ai_seam_repair:
            image = self._repair_seam(job, image, snapshot.task_id, stamp)
        if job.local_upscale and self._upscaler is not None:
            if self._cancel.is_set():
                raise EnvironmentJobCancelled()
            self._report("Upscaling")
            image = self._upscaler(image)
        self._report("Writing the panorama")
        target = job.output_dir / f"environment_{stamp}.png"
        write_png(target, close_seam(image))
        return target

    def _repair_seam(self, job: EnvironmentJob, image: panorama.FloatImage, task_id: str,
                     stamp: str) -> panorama.FloatImage:
        """One history record: the panorama task shows as repairing, then holds the repaired panorama."""
        self._report("Repairing the seam")
        self._service.mark_task_repairing(task_id)
        repaired_png = ""
        try:
            crop_path = job.output_dir / f"environment_{stamp}_seam.png"
            write_png(crop_path, panorama.blank_seam(panorama.seam_crop(image)))
            repaired_path = self._generate_hidden(ImageGenerationRequest(
                prompt=_SEAM_REPAIR_PROMPT, reference_images=(str(crop_path),), model_name=job.model_name,
                action="generate", aspect_ratio=job.seam_aspect_ratio, resolution=job.resolution))
            size = panorama.seam_crop_box(image.shape[1], image.shape[0])[1]
            repaired = panorama.resize(read_image(repaired_path), size, size)
            if not panorama.seam_gap_filled(repaired):
                logger.warning("Panorama seam repair left the strip unpainted; keeping the local blend")
                return image
            image = panorama.merge_seam_repair(image, repaired)
            panorama_path = job.output_dir / f"environment_{stamp}_panorama.png"
            write_png(panorama_path, close_seam(image))
            repaired_png = str(panorama_path)
            return image
        finally:
            self._service.finish_task_repair(task_id, repaired_png)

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
                raise EnvironmentJobCancelled()
            snapshot = self._service.get_task(snapshot.task_id)
        if snapshot.status != "success":
            raise GenerationServiceError(snapshot.error_message or f"Generation {snapshot.status}")
        for mime_type, path in snapshot.outputs:
            if mime_type.startswith("image/") or Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                return path
        raise GenerationServiceError("The generation returned no image")
