"""Validate and freeze one ordered edit request before either submission exit."""
from __future__ import annotations

import os
import json
from dataclasses import dataclass
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from ...logger import logger
from ...ops.ai_edit_image import build_native_edit_submission
from ...utils import get_temp_folder
from ...utils.render import capture_render_context
from ..account import Account
from ..clients.client_pricing import compute_price
from ..clients.submission_gate import require_submission
from ..config.model_registry import ModelRegistry
from ..core.pricing import PricingService
from ..tasks import TaskManager, UniversalModelTask
from .layers import EditSession
from .prompt import compose_edit_prompt, compose_whole_image_prompt
from .rasterize import save_layer_mask
from .guide_image import save_spatial_guide

if TYPE_CHECKING:
    from ..config.model_config import ModelConfig

_MASK_PREFIX = "image_edit_mask"
_GUIDE_PREFIX = "image_edit_spatial_guide"
_MAX_BATCH_COUNT = 16


@dataclass(frozen=True)
class PreparedEdit:
    model_name: str
    prompt: str
    image_paths: tuple[str, ...]


@dataclass(frozen=True)
class PreparedWholeImage:
    model_name: str
    model_id: str
    prompt: str
    image_paths: tuple[str, ...]
    input_hashes: tuple[str, ...]
    resolution: str | None
    aspect_ratio: str
    batch_count: int
    document_id: str = ""
    base_revision: int | None = None
    replace_original: bool = False

    def submission_params(self) -> dict[str, str | bool | list[str]]:
        params: dict[str, str | bool | list[str]] = {
            "main_image": self.image_paths[0],
            "prompt": self.prompt,
            "reference_images": list(self.image_paths[1:]),
            "aspect_ratio": self.aspect_ratio,
            "__action": "edit",
        }
        if self.resolution is not None:
            params["resolution"] = self.resolution
        if self.replace_original:
            params["__replace_original"] = True
        return params


class PartialWholeImageSubmissionError(RuntimeError):
    """A batch stopped after some paid requests had already been submitted."""

    def __init__(self, task_ids: tuple[str, ...], requested_count: int, cause: Exception) -> None:
        self.submitted_task_ids = task_ids
        self.requested_count = requested_count
        super().__init__(
            f"{len(task_ids)} of {requested_count} image edits were submitted; "
            f"remaining requests were not sent: {cause}"
        )


def _whole_batch_count(value: int) -> int:
    if type(value) is not int or not 1 <= value <= _MAX_BATCH_COUNT:
        raise ValueError(f"Image edit count must be between 1 and {_MAX_BATCH_COUNT}")
    return value


def _whole_reference_budget(model: ModelConfig, additional_count: int) -> None:
    definition = model.get_parameter("reference_images") or {}
    limit = definition.get("limit")
    if type(limit) is not int or limit <= 0:
        raise ValueError("No compatible editing model")
    if 1 + additional_count > limit:
        raise ValueError("Reference limit reached")


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def request_fingerprint(
    document_id: str,
    base_revision: int,
    scope: str,
    model_name: str,
    params: dict[str, str | bool | list[str]],
    batch_count: int = 1,
) -> str:
    """Identify a charged edit by frozen inputs, independent of temp filenames."""
    if not document_id or type(base_revision) is not int or base_revision < 0:
        raise ValueError("A document identity and revision are required")
    frozen = dict(params)
    for key in ("main_image", "mask_image"):
        path = frozen.get(key)
        if isinstance(path, str) and path:
            frozen[key] = _file_hash(Path(path))
    references = frozen.get("reference_images")
    if isinstance(references, list):
        frozen["reference_images"] = [_file_hash(Path(path)) for path in references]
    encoded = json.dumps(
        [document_id, base_revision, scope, model_name, batch_count, frozen],
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def prepare_whole_image(
    session: EditSession,
    *,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
    batch_count: int = 1,
    replace_original: bool = False,
    document_id: str = "",
    base_revision: int | None = None,
    model_registry: ModelRegistry | None = None,
) -> PreparedWholeImage:
    """Freeze a mask-free edit request against the current model catalog."""
    _whole_batch_count(batch_count)
    if type(replace_original) is not bool:
        raise TypeError("Replace-original must be boolean")
    if bool(document_id) != (base_revision is not None):
        raise ValueError("Document identity and revision must be supplied together")
    if base_revision is not None and (type(base_revision) is not int or base_revision < 0):
        raise ValueError("Document revision must be non-negative")
    if not session.global_prompt.strip():
        raise ValueError("Describe the whole-image edit")
    if session.image_width <= 0 or session.image_height <= 0:
        raise ValueError("Source image is unavailable")
    if not session.model_name:
        raise ValueError("No generation model is selected")
    if not session.image_path or any(not path for path in session.reference_paths):
        raise ValueError("An image input is unavailable")
    registry = model_registry or ModelRegistry.get_instance()
    _whole_reference_budget(registry.get_model(session.model_name), len(session.reference_paths))
    try:
        paths = tuple(Path(path).resolve(strict=True) for path in (session.image_path, *session.reference_paths))
    except (OSError, TypeError) as error:
        raise ValueError("An image input is unavailable") from error
    if any(not path.is_file() for path in paths):
        raise ValueError("An image input is unavailable")
    model_id, params = build_native_edit_submission(
        model_registry=registry,
        model_name=session.model_name,
        prompt=compose_whole_image_prompt(session),
        origin_image_path=paths[0].as_posix(),
        reference_image_paths=[path.as_posix() for path in paths[1:]],
        mask_image_path="",
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        replace_original=replace_original,
    )
    hashes = tuple(_file_hash(path) for path in paths)
    resolved_resolution = params.get("resolution")
    return PreparedWholeImage(
        session.model_name, model_id, str(params["prompt"]),
        tuple(path.as_posix() for path in paths), hashes,
        resolved_resolution if isinstance(resolved_resolution, str) else None,
        str(params["aspect_ratio"]), batch_count,
        document_id, base_revision, replace_original,
    )


def estimate_whole_image_price(
    session: EditSession,
    *,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
    batch_count: int = 1,
    model_registry: ModelRegistry | None = None,
    pricing_service: PricingService | None = None,
) -> int | None:
    """Quote all requested images, including while the prompt is still empty."""
    _whole_batch_count(batch_count)
    registry = model_registry or ModelRegistry.get_instance()
    model = registry.get_model(session.model_name)
    _whole_reference_budget(model, len(session.reference_paths))
    _, params = build_native_edit_submission(
        model_registry=registry,
        model_name=session.model_name,
        prompt="",
        origin_image_path=session.image_path,
        reference_image_paths=list(session.reference_paths),
        mask_image_path="",
        resolution=resolution,
        aspect_ratio=aspect_ratio,
    )
    return compute_price(
        pricing_service or PricingService.get_instance(),
        session.model_name, model, params, batch_count, "None",
    )


def submit_whole_image(
    prepared: PreparedWholeImage,
    *,
    history_submitter: Callable[[str, dict[str, str | bool | list[str]]], str] | None = None,
    revision_getter: Callable[[], int] | None = None,
) -> tuple[str, ...]:
    """Submit each image once; partial failures report IDs already charged."""
    account = Account.get_instance()
    require_submission(account, ModelRegistry.get_instance().get_model_by_id(prepared.model_id))
    if prepared.base_revision is not None and revision_getter is None:
        raise ValueError("Document revision must be checked before submission")
    if not prepared.image_paths or len(prepared.image_paths) != len(prepared.input_hashes):
        raise ValueError("Prepared image inputs are incomplete")
    _whole_batch_count(prepared.batch_count)
    submitted: list[str] = []
    try:
        for _ in range(prepared.batch_count):
            if (prepared.base_revision is not None and revision_getter is not None
                    and revision_getter() != prepared.base_revision):
                raise ValueError("The image document changed after the request was prepared")
            if any(_file_hash(Path(path)) != digest for path, digest in
                   zip(prepared.image_paths, prepared.input_hashes)):
                raise ValueError("An image input changed after the request was prepared")
            params = prepared.submission_params()
            if history_submitter is not None:
                task_id = history_submitter(prepared.model_name, params)
            else:
                task = UniversalModelTask(
                    model_id=prepared.model_id,
                    auth=account.task_auth(ModelRegistry.get_instance().get_model_by_id(prepared.model_id)),
                    params=params,
                    context=capture_render_context(),
                )
                TaskManager.get_instance().submit_task(task)
                task_id = task.task_id
            submitted.append(task_id)
    except Exception as error:
        if submitted:
            raise PartialWholeImageSubmissionError(tuple(submitted), prepared.batch_count, error) from error
        raise
    return tuple(submitted)


def validate_session(session: EditSession) -> None:
    """Reject incomplete drafts before exporting or changing live client state."""
    limit = reference_limit(session.model_name)
    if limit <= 0:
        raise ValueError("No compatible editing model")
    if session.image_width <= 0 or session.image_height <= 0:
        raise ValueError("Source image is unavailable")
    for path in (session.image_path, *session.reference_paths):
        if not path or not Path(path).is_file():
            raise ValueError("A reference image is unavailable")
    layers = session.uploadable_layers
    if not layers:
        raise ValueError("Paint a mask first")
    if len(layers) > 32:
        raise ValueError("Select at most 32 regions for one AI edit")
    if any(not layer.description.strip() for layer in layers):
        raise ValueError("Describe each painted region")
    if session.used_slots() > limit:
        raise ValueError("Reference limit reached")


def prepare_session(session: EditSession) -> PreparedEdit:
    validate_session(session)
    prompt = compose_edit_prompt(session)
    paths = (session.image_path, export_spatial_guide(session), *session.reference_paths)
    return PreparedEdit(session.model_name, prompt, tuple(paths))


def reference_limit(model_name: str) -> int:
    """Unknown capability is unavailable, never a fabricated upload allowance."""
    try:
        model = ModelRegistry.get_instance().get_model(model_name)
    except (KeyError, ValueError):
        return 0
    if not model.supports_action("edit"):
        return 0
    definition = model.get_parameter("reference_images") or {}
    limit = definition.get("limit")
    return limit if type(limit) is int and limit > 0 else 0


def export_session_masks(session: EditSession, temp_folder: str | None = None) -> list[str]:
    """Rasterize every uploadable layer into a temp PNG, in prompt order."""
    if session.image_width <= 0 or session.image_height <= 0:
        raise ValueError("Session image size is not resolved yet")
    folder = temp_folder or get_temp_folder(prefix=_MASK_PREFIX)
    paths: list[str] = []
    for layer in session.uploadable_layers:
        destination = os.path.join(folder, f"{_MASK_PREFIX}_{layer.id}.png")
        paths.append(save_layer_mask(layer, session.image_width, session.image_height, destination))
    return paths


def export_spatial_guide(session: EditSession, temp_folder: str | None = None) -> str:
    """Export one pixel-aligned guide; individual masks stay local only."""
    folder = temp_folder or get_temp_folder(prefix=_GUIDE_PREFIX)
    destination = os.path.join(folder, f"{_GUIDE_PREFIX}.png")
    return save_spatial_guide(session, destination)


def submit_session(
    session: EditSession,
    *,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
    replace_original: bool = False,
    history_submitter: Callable[[str, dict[str, str | bool | list[str]]], str] | None = None,
) -> str:
    """Export the colour guide, compose the prompt and submit one edit task.

    Returns the submitted task id; raises ``ValueError`` on invalid input
    and propagates submission failures.
    Unspecified options use the selected model's current catalog defaults.
    """
    if not session.model_name:
        raise ValueError("No generation model is selected")
    account = Account.get_instance()
    require_submission(account, ModelRegistry.get_instance().get_model(session.model_name))

    prepared = prepare_session(session)

    model_registry = ModelRegistry.get_instance()
    model_id, params = build_native_edit_submission(
        model_registry=model_registry,
        model_name=session.model_name,
        prompt=prepared.prompt,
        origin_image_path=prepared.image_paths[0],
        reference_image_paths=list(prepared.image_paths[1:]),
        mask_image_path="",
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        replace_original=replace_original,
    )
    logger.info("image edit submit model=%s task_model_id=%s inputs=%d", session.model_name, model_id, len(prepared.image_paths))

    if history_submitter is not None:
        return history_submitter(session.model_name, params)

    task = UniversalModelTask(
        model_id=model_id,
        auth=account.task_auth(model_registry.get_model_by_id(model_id)),
        params=params,
        context=capture_render_context(),
    )
    TaskManager.get_instance().submit_task(task)
    return task.task_id
