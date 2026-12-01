"""Editor-facing local AI service: availability, downloads and document edits.

Document edits run on the editor's pixel worker. They take frozen numpy
inputs captured on the main thread and return a candidate state for the
editor's existing staged, undoable commit path.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ..document_elements import CandidateState, DocumentElements
from ..matting import matte_alpha_state, matting_input
from .catalog import DEFAULT_UPSCALE_MODEL, MODELS, Artifact, ModelSpec, RuntimeSpec
from .downloads import LocalAIDownloads, Transport, requests_transport
from .inference import LocalAIEngine, ProgressCallback, shared_engine
from .matte_refine import BrushStroke, MatteAdjust, recompute_alpha, refine_alpha, resize_alpha
from .store import LocalAIStore, activate_runtime, current_runtime

MATTE_WORK_EDGE = 2048
MAX_DOCUMENT_EDGE = 8192


class LocalAIService:
    def __init__(self, store: LocalAIStore | None = None, *, runtime: RuntimeSpec | None = None,
                 transport: Transport = requests_transport) -> None:
        self.store = store or LocalAIStore()
        self.runtime = runtime or current_runtime()
        self.downloads = LocalAIDownloads(self.store, transport)

    @property
    def supported(self) -> bool:
        return self.runtime is not None

    def missing(self, model_id: str) -> tuple[Artifact, ...]:
        if self.runtime is None:
            return ()
        return self.store.missing(self.runtime, (MODELS[model_id],))

    def download(self, model_id: str) -> bool:
        if self.runtime is None:
            return False
        return self.downloads.start(self.runtime, (MODELS[model_id],))

    def engine(self) -> LocalAIEngine:
        if self.runtime is None:
            raise RuntimeError("Local AI is not available on this platform")
        return shared_engine(activate_runtime(self.store, self.runtime), self.runtime.provider)

    def model(self, model_id: str) -> tuple[ModelSpec, Path]:
        spec = MODELS[model_id]
        if not self.store.model_ready(spec):
            raise RuntimeError(f"{spec.label} is not downloaded")
        return spec, self.store.model_path(spec)

    def close(self) -> None:
        # The worker is a daemon and stops at its next chunk; never stall Blender's exit on a slow read.
        self.downloads.close(timeout=1.0)


def freeze_matte_input(elements: DocumentElements, target: str) -> np.ndarray:
    """Main thread: the native pixels the matte is computed for and checked against."""
    return matting_input(elements, target)


def _matte_work_input(original: np.ndarray) -> np.ndarray:
    height, width = original.shape[:2]
    if max(width, height) <= MATTE_WORK_EDGE:
        return original
    # The network sees 1024 square anyway; shrink the full-size float copy first.
    ratio = MATTE_WORK_EDGE / max(width, height)
    return DocumentElements.resample_rgba_array(
        original, max(1, round(width * ratio)), max(1, round(height * ratio)), method="bilinear")


def matte_work_alpha(service: LocalAIService, original: np.ndarray, model_id: str) -> np.ndarray:
    """Background thread: the raw float matte at the work resolution, kept for live refinement."""
    spec, path = service.model(model_id)
    work = _matte_work_input(original)
    height, width = work.shape[:2]
    return service.engine().matte(spec, path, work[..., :3], (width, height))


def recomputed_work_alpha(original: np.ndarray, raw_alpha: np.ndarray,
                          strokes: tuple[BrushStroke, ...]) -> np.ndarray:
    """Background thread: bake the strokes into the work matte, re-estimated from image colour."""
    height, width = raw_alpha.shape
    work = _matte_work_input(original)
    if work.shape[:2] != (height, width):
        work = DocumentElements.resample_rgba_array(work, width, height, method="bilinear")
    return recompute_alpha(work[..., :3], raw_alpha, strokes, width / max(1, original.shape[1]))


def refined_matte_state(elements: DocumentElements, target: str, original: np.ndarray, raw_alpha: np.ndarray,
                        adjust: MatteAdjust, strokes: tuple[BrushStroke, ...]) -> CandidateState:
    """Worker: refine the work matte at full size exactly as the dialog previewed it."""
    height, width = original.shape[:2]
    alpha = refine_alpha(resize_alpha(raw_alpha, width, height), adjust, strokes)
    return matte_alpha_state(elements, target, original, np.rint(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8))


def can_upscale(width: int, height: int) -> bool:
    return 0 < width * 2 <= MAX_DOCUMENT_EDGE and 0 < height * 2 <= MAX_DOCUMENT_EDGE


def upscale_state(state: CandidateState, rgb2x: np.ndarray) -> tuple[CandidateState, int, int]:
    """Double the document: model RGB for the Background, bicubic alpha, scaled layer placement."""
    height, width = state.base.shape[:2]
    if rgb2x.shape != (height * 2, width * 2, 3) or rgb2x.dtype != np.uint8:
        raise ValueError("Upscaled pixels do not match the document")
    scaled, out_w, out_h = DocumentElements.image_size_state(state, width * 2, height * 2, "bicubic")
    base = scaled.base.copy()
    base[..., :3] = rgb2x
    return replace(scaled, base=base), out_w, out_h


def local_upscale_state(service: LocalAIService, state: CandidateState,
                        model_id: str = DEFAULT_UPSCALE_MODEL,
                        progress: ProgressCallback | None = None) -> tuple[CandidateState, int, int]:
    """Worker: AI 2x of the committed ``state``."""
    height, width = state.base.shape[:2]
    if not can_upscale(width, height):
        raise ValueError("The upscaled image would exceed 8192 pixels")
    spec, path = service.model(model_id)
    rgb2x = service.engine().upscale2x(spec, path, state.base[..., :3], progress=progress)
    return upscale_state(state, rgb2x)
