"""Split-pipeline inference: CPU stage graphs around a GPU (DirectML) core model.

Pure numpy in, numpy out. Sessions are cached per process and every run is
serialised, so callers may use one engine from any single worker thread.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Protocol

import numpy as np

from ....logger import logger
from . import onnx_stages
from .catalog import ExecutionProvider, ModelSpec

ProgressCallback = Callable[[float], None]

UPSCALE_TILE = 512
UPSCALE_BORDER = 16


class _SessionOptions(Protocol):
    graph_optimization_level: int
    enable_mem_pattern: bool
    execution_mode: int


class _Session(Protocol):
    def run(self, output_names: list[str] | None, input_feed: dict[str, np.ndarray]) -> list[np.ndarray]: ...


class LocalAIEngine:
    def __init__(self, ort: ModuleType, provider: ExecutionProvider) -> None:
        self._ort = ort
        self._gpu = provider == "dml" and "DmlExecutionProvider" in ort.get_available_providers()
        self._lock = threading.Lock()
        self._cores: dict[Path, _Session] = {}
        self._stages: dict[str, _Session] = {}

    @property
    def uses_gpu(self) -> bool:
        return self._gpu

    def _options(self, gpu: bool) -> _SessionOptions:
        ort = self._ort
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if gpu:
            # DirectML rejects memory patterns and parallel execution.
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return options

    def _stage(self, name: str, data: bytes) -> _Session:
        session = self._stages.get(name)
        if session is None:
            session = self._ort.InferenceSession(data, self._options(False), providers=["CPUExecutionProvider"])
            self._stages[name] = session
        return session

    def _core(self, path: Path) -> _Session:
        session = self._cores.get(path)
        if session is None:
            providers = (["DmlExecutionProvider"] if self._gpu else []) + ["CPUExecutionProvider"]
            session = self._ort.InferenceSession(str(path), self._options(self._gpu), providers=providers)
            self._cores[path] = session
        return session

    def _run_core(self, path: Path, spec: ModelSpec, x: np.ndarray) -> np.ndarray:
        try:
            return self._core(path).run([spec.output_name], {spec.input_name: x})[0]
        except Exception:
            if not self._gpu:
                raise
            # A failed GPU run can leave the DirectML device unusable; stay on CPU.
            logger.warning("Local AI GPU inference failed; falling back to CPU", exc_info=True)
            self._gpu = False
            self._cores.clear()
            return self._core(path).run([spec.output_name], {spec.input_name: x})[0]

    def matte(self, spec: ModelSpec, path: Path, rgb: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
        """``rgb`` uint8 [h,w,3] -> foreground alpha float32 [H,W] in 0..1 for ``output_size`` (W, H).

        Callers may pass a reduced copy of a large image; the network input is
        ``spec.resolution`` square either way and the alpha is resized back.
        """
        width, height = output_size
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], np.float32) * np.float32(1 / 255)
        side = spec.resolution
        with self._lock:
            pre = self._stage("matte_pre", onnx_stages.matte_pre())
            net = pre.run(None, {"rgb": x, "size": np.array([1, 3, side, side], np.int64)})[0]
            logits = self._run_core(path, spec, net).astype(np.float32, copy=False)
            post = self._stage("matte_post", onnx_stages.matte_post())
            alpha = post.run(None, {"logits": logits, "size": np.array([1, 1, height, width], np.int64)})[0]
        return alpha[0, 0]

    def upscale2x(self, spec: ModelSpec, path: Path, rgb: np.ndarray, *,
                  progress: ProgressCallback | None = None,
                  tile: int = UPSCALE_TILE, border: int = UPSCALE_BORDER) -> np.ndarray:
        """``rgb`` uint8 [H,W,3] -> uint8 [2H,2W,3]: tiled 4x model, then 2x2 average pooling.

        Tiles overlap by ``border`` source pixels of reflected context so seams
        never see an image edge; the GPU never holds the whole 4x image.
        """
        if spec.resolution != 4:
            raise ValueError(f"{spec.label} is not a 4x upscaler")
        height, width = rgb.shape[:2]
        padded = np.pad(rgb, ((border, border), (border, border), (0, 0)), mode="reflect")
        out = np.empty((height * 2, width * 2, 3), np.uint8)
        origins = [(y, x) for y in range(0, height, tile) for x in range(0, width, tile)]
        crop = border * 2
        with self._lock:
            pool = self._stage("sr_pool2", onnx_stages.sr_pool2())
            for index, (y, x) in enumerate(origins):
                th, tw = min(tile, height - y), min(tile, width - x)
                patch = padded[y:y + th + 2 * border, x:x + tw + 2 * border]
                net = np.ascontiguousarray(patch.transpose(2, 0, 1)[None], np.float32) * np.float32(1 / 255)
                y4 = self._run_core(path, spec, net).astype(np.float32, copy=False)
                y2 = pool.run(None, {"y": y4})[0][0]
                kept = y2[:, crop:crop + th * 2, crop:crop + tw * 2].transpose(1, 2, 0)
                out[y * 2:(y + th) * 2, x * 2:(x + tw) * 2] = np.rint(kept * 255.0)
                if progress is not None:
                    progress((index + 1) / len(origins))
        return out


_ENGINE_LOCK = threading.Lock()
_ENGINE: LocalAIEngine | None = None


def shared_engine(ort: ModuleType, provider: ExecutionProvider) -> LocalAIEngine:
    """One engine per process so GPU sessions are created once."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None or _ENGINE._ort is not ort:
            _ENGINE = LocalAIEngine(ort, provider)
        return _ENGINE
