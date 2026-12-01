"""Durable local matte jobs; history receives the native transparent result."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from threading import RLock

from ..assets.paths import app_data_dir
from ...utils.image_processor import ImageProcessor
from .document import MattingTransform, _decode_matting_transform
from .matting_pixels import compose_grayscale_matte


_LOCK = RLock()


class MattingOutputError(ValueError):
    """A downloaded matte cannot be published as a transparent result."""


def _directory(task_id: str) -> Path:
    return app_data_dir() / "matting_tasks" / sha256(task_id.encode()).hexdigest()


def register_matting_output(task_id: str, source: Path, transform: MattingTransform) -> None:
    """Freeze local processing before dispatch, without adding API parameters."""
    with _LOCK:
        directory = _directory(task_id)
        manifest = directory / "job.json"
        payload = {"version": 1, "task_id": task_id, "transform": asdict(transform),
                   "source_sha256": sha256(source.read_bytes()).hexdigest()}
        encoded = json.dumps(payload, sort_keys=True)
        if manifest.is_file():
            if json.loads(manifest.read_text(encoding="utf-8")) != json.loads(encoded):
                raise MattingOutputError("The frozen background-removal input changed.")
            return
        directory.mkdir(parents=True, exist_ok=True)
        copyfile(source, directory / "source.pending.png")
        (directory / "source.pending.png").replace(directory / "source.png")
        pending = directory / "job.pending.json"
        pending.write_text(encoded, encoding="utf-8")
        pending.replace(manifest)


def native_matting_output(task_id: str) -> Path | None:
    path = _directory(task_id) / "result.png"
    return path if path.is_file() else None


def finalize_matting_data(task_id: str, data: list[tuple[str, str | bytes]]) -> list[tuple[str, str | bytes]]:
    """Synchronous-provider worker adapter, before its completion callback."""
    with _LOCK:
        directory = _directory(task_id)
        if not (directory / "job.json").is_file():
            return data
        if len(data) != 1 or not isinstance(data[0][1], bytes):
            raise MattingOutputError("Background removal requires exactly one model result.")
        path = directory / "download.raw"
        path.write_bytes(data[0][1])
        outputs = finalize_matting_outputs(task_id, [(data[0][0], str(path))])
        return [("image/png", Path(outputs[0][1]).read_bytes())]


def finalize_matting_outputs(task_id: str, outputs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Run on result workers, before success/history/notifications see any mask."""
    with _LOCK:
        directory = _directory(task_id)
        manifest = directory / "job.json"
        if not manifest.is_file():
            return outputs
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            if payload["version"] != 1 or payload["task_id"] != task_id:
                raise ValueError("Invalid background-removal output job.")
            transform = _decode_matting_transform(payload["transform"])
            if transform is None:
                raise ValueError("Background-removal geometry is missing.")
            ready = native_matting_output(task_id)
            if ready is not None:
                return [("image/png", ready.as_posix())]
            if len(outputs) != 1:
                raise ValueError("Background removal requires exactly one model result.")
            source_path = directory / "source.png"
            if sha256(source_path.read_bytes()).hexdigest() != payload["source_sha256"]:
                raise ValueError("The frozen background-removal input changed.")
            source = ImageProcessor._load_straight_rgba_array(str(source_path))
            result_path = Path(outputs[0][1])
            result = ImageProcessor._load_straight_rgba_array(str(result_path))
            if source is None or result is None:
                raise ValueError("The background-removal image or matte could not be decoded.")
            native = compose_grayscale_matte(source, result, transform)
            copyfile(result_path, directory / "mask.raw")
            pending = directory / "result.pending.png"
            if not ImageProcessor._save_straight_rgba_array(str(pending), native):
                raise OSError("The transparent background-removal result could not be saved.")
            ready = directory / "result.png"
            pending.replace(ready)
            return [("image/png", ready.as_posix())]
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise MattingOutputError(str(error)) from error
