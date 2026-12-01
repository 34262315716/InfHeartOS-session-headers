"""Frozen background-removal requests and resource-preserving candidate adoption.

The adapter submits exactly once. An ambiguous outcome stays unknown and is
reconciled by the existing history reader, never retried automatically.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from .document import ImageDocument, ImageRecipe, ImageSubmission
from .document_elements import DocumentElements, _State, _read_rgba, _save_state, _write_png
from .matting_pixels import recipe_for, transform_for_size
from .pixel_layers import composite_layers


BACKGROUND = "background"
Dispatch = Callable[[str, str], str | None]
InFlight = Callable[[ImageSubmission], bool]
PngWriter = Callable[[Path, np.ndarray], None]
RgbaReader = Callable[[Path], np.ndarray]


def _require_document(document: ImageDocument, elements: DocumentElements) -> None:
    if elements.document is not document:
        raise ValueError("Background removal must use the same image document")


def matting_input(elements: DocumentElements, target: str) -> np.ndarray:
    """Freeze native pixels, including the active mask but excluding transforms."""
    if target == BACKGROUND:
        return elements.base_rgba()
    item = elements._element(target)
    if item.locked:
        raise ValueError("Unlock the pixel layer before editing")
    pixels = item.pixel.pixels.copy()
    if item.pixel.mask_enabled and item.pixel.visibility_mask is not None:
        alpha = pixels[..., 3].astype(np.uint16) * item.pixel.visibility_mask
        pixels[..., 3] = ((alpha + 127) // 255).astype(np.uint8)
    return pixels


def submit_matting(document: ImageDocument, elements: DocumentElements, target: str,
                   dispatch: Dispatch, *, in_flight: InFlight, write_png: PngWriter = _write_png,
                   grayscale: bool = False) -> ImageSubmission:
    _require_document(document, elements)
    rgba = matting_input(elements, target)
    return _submit_pixels(document, rgba, target, dispatch, in_flight=in_flight,
                          write_png=write_png, grayscale=grayscale)


def submit_background_matting(document: ImageDocument, dispatch: Dispatch, *,
                              in_flight: InFlight) -> ImageSubmission:
    """Submit a private menu document without imposing pixel-layer editor limits."""
    rgba = _read_rgba(document.current_path)
    return _submit_pixels(document, rgba, BACKGROUND, dispatch, in_flight=in_flight,
                          write_png=_write_png, grayscale=True)


def _submit_pixels(document: ImageDocument, rgba: np.ndarray, target: str, dispatch: Dispatch,
                   *, in_flight: InFlight, write_png: PngWriter, grayscale: bool) -> ImageSubmission:
    revision = document.revision
    transform = transform_for_size(rgba.shape[1], rgba.shape[0]) if grayscale else None
    recipe = recipe_for(transform) if transform is not None else ImageRecipe()
    processing = (f"{recipe.model}:grayscale-v2:{recipe.resolution}:{recipe.aspect_ratio}:"
                  if transform is not None else "")
    signature = sha256((f"matting:{processing}{document.id}:{revision}:{target}:".encode()
                        + rgba.tobytes())).hexdigest()
    # Only a request still running blocks a repeat of the same pixels; a
    # finished, failed, deleted or unknown task never blocks an explicit retry.
    if any(item.signature == signature and item.status in ("pending", "unknown") and in_flight(item)
           for item in document.submissions):
        raise ValueError("Background removal is already running for this revision.")
    task_id = str(uuid4())
    with TemporaryDirectory(prefix="image-matting-input-") as directory:
        input_path = Path(directory) / "input.png"
        write_png(input_path, rgba)
        submission = document.queue_submission(task_id, base_revision=revision,
            signature=signature, label="Remove background", kind="matting",
            target_element_id=target, input_path=input_path,
            recipe=recipe, matting_transform=transform)
    # The document owns the upload bytes before the client can start a worker.
    try:
        actual_id = dispatch(str(document.workspace / submission.input_asset), task_id)
        if actual_id != task_id:
            raise RuntimeError("Background-removal submission status is unknown. Check generation history.")
    except Exception:
        document.set_submission_status(task_id, "unknown")
        raise
    return submission


def _candidate_state(document: ImageDocument, elements: DocumentElements, candidate_id: str,
                     read_rgba: RgbaReader) -> _State:
    _require_document(document, elements)
    candidate = next((item for item in document.candidates if item.id == candidate_id), None)
    if candidate is None:
        raise KeyError(candidate_id)
    if (candidate.kind != "matting" or candidate.status != "ready"
            or candidate.base_revision != document.revision):
        raise ValueError("The matting result is no longer based on this revision")
    original = read_rgba(document.workspace / candidate.input_asset)
    result = read_rgba(document.candidate_path(candidate_id))
    if (not isinstance(original, np.ndarray) or original.dtype != np.uint8
            or original.ndim != 3 or original.shape[2] != 4):
        raise ValueError("Frozen background-removal input must be uint8 RGBA")
    if (not isinstance(result, np.ndarray) or result.dtype != np.uint8 or result.shape != original.shape
            or result.ndim != 3 or result.shape[2] != 4
            or (candidate.frame.width, candidate.frame.height) != (original.shape[1], original.shape[0])):
        raise ValueError("Background-removal dimensions differ from the frozen input")
    return matte_alpha_state(elements, candidate.target_element_id, original, result[..., 3])


def matte_alpha_state(elements: DocumentElements, target: str, original: np.ndarray, alpha: np.ndarray) -> _State:
    """Intersect a uint8 matte with the frozen ``matting_input`` alpha of ``target``.

    RGB from a matting model is never allowed to replace native source pixels:
    the Background keeps its pixels with a reduced alpha, and a layer receives
    the matte as its editable visibility mask.
    """
    state = elements._state()
    if target == BACKGROUND:
        if not np.array_equal(original, state.base):
            raise ValueError("The background changed after submission")
        base = state.base.copy()
        base[..., 3] = np.minimum(original[..., 3], alpha)
        return replace(state, base=base)
    item = elements._element(target)
    if not np.array_equal(original, matting_input(elements, item.id)):
        raise ValueError("The pixel layer changed after submission")
    source_alpha = item.pixel.pixels[..., 3].astype(np.float32)
    target_alpha = np.minimum(original[..., 3], alpha).astype(np.float32)
    mask = np.zeros_like(source_alpha)
    np.divide(target_alpha * 255.0, source_alpha, out=mask, where=source_alpha > 0)
    matte = np.rint(np.clip(mask, 0, 255)).astype(np.uint8)
    pixel = replace(item.pixel, visibility_mask=matte, mask_enabled=True)
    return elements._replace_pixel(item.id, pixel)


def preview_matting_candidate(document: ImageDocument, elements: DocumentElements, candidate_id: str,
                              *, read_rgba: RgbaReader = _read_rgba) -> np.ndarray:
    state = _candidate_state(document, elements, candidate_id, read_rgba)
    return composite_layers(state.render_base(), tuple(item.pixel for item in state.elements))


def accept_matting_candidate(document: ImageDocument, elements: DocumentElements, candidate_id: str,
                             *, read_rgba: RgbaReader = _read_rgba,
                             write_png: PngWriter = _write_png) -> bool:
    state = _candidate_state(document, elements, candidate_id, read_rgba)
    height, width = state.base.shape[:2]
    pixels = composite_layers(state.render_base(), tuple(item.pixel for item in state.elements))
    with TemporaryDirectory(prefix="image-matting-adopt-") as directory:
        resource, output = Path(directory) / "pixels.zip", Path(directory) / "composite.png"
        _save_state(resource, state, width, height)
        write_png(output, pixels)
        return document.accept_matting_candidate(candidate_id,
            composited_frame=output, pixel_layers=resource)
