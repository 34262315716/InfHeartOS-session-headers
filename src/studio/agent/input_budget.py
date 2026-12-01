"""Model-specific send validation; editable references have no model quota."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable

from .attachment_inputs import PendingAttachment, expanded_attachment_inputs
from .messages import build_user_message, is_reference_image, classify_reference_attachment, project_messages_for_model
from ..core.media_normalize import prepare_vision_image

if TYPE_CHECKING:
    from .config import ModelOption


_LIMITS = frozenset(("max_images", "max_files", "max_total_bytes", "max_file_bytes"))


def normalize_input_limits(value: dict | None) -> dict[str, int]:
    """Unknown is deliberately absent, never an invented provider limit."""
    if not isinstance(value, dict):
        return {}
    return {key: number for key, number in value.items()
            if key in _LIMITS and type(number) is int and number >= 0}


@dataclass(frozen=True)
class InputBudgetResult:
    allowed: bool
    reason: str = ""
    images: int = 0
    files: int = 0
    source_bytes: int = 0
    limits_known: bool = False
    reason_id: str = ""
    reason_values: dict[str, str | int] = field(default_factory=dict)

    def format_reason(self, translate: Callable[[str], str]) -> str:
        """Resolve language on the UI thread, retaining plain English for logs."""
        return translate(self.reason_id or self.reason).format(**self.reason_values) if self.reason_id else translate(self.reason)


def validate_model_inputs(model: ModelOption | None, items: Iterable[PendingAttachment]) -> InputBudgetResult:
    """Validate known native-input limits without uploading or changing drafts.

    Models, audio and video are available through tools rather than pretending
    to be native vision parts. Limits count the actual image/document parts.
    Bytes are a conservative source-file preflight; transport rechecks its own
    individual representation constraints before dispatch.
    """
    if model is None:
        return InputBudgetResult(False, "No model configured. Add a provider and model in add-on preferences.")
    return _validate_paths(model, ((item.path, is_reference_image(item.path))
        for item in expanded_attachment_inputs(items)), native_bytes=True)


def validate_conversation_inputs(model: ModelOption, items: Iterable[PendingAttachment], history: Iterable[dict],
                                 history_images: int) -> InputBudgetResult:
    expanded = tuple(expanded_attachment_inputs(items))
    files = tuple(item for item in expanded if not is_reference_image(item.path))
    current = build_user_message("",
        ((item.path, "auto") for item in expanded if is_reference_image(item.path)),
        (item.path for item in files),
        file_previews={item.path: item.preview_path for item in files if item.preview_path},
        local_references={item.path: item.local_reference for item in expanded if item.local_reference})
    projected = project_messages_for_model((*history, current), supports_vision=model.supports_vision,
        supports_file_input=model.supports_file_input, max_history_images=history_images)
    return validate_request_inputs(model, projected)


def validate_request_inputs(model: ModelOption, messages: Iterable[dict]) -> InputBudgetResult:
    """Last worker-side guard includes history and every actually sent image."""
    paths = ((part["path"], part.get("type") == "local_image")
        for message in messages if isinstance(message.get("content"), list)
        for part in message["content"] if isinstance(part, dict)
        and part.get("type") in {"local_image", "local_file"} and part.get("path"))
    return _validate_paths(model, paths, native_bytes=True)


def _validate_paths(model: ModelOption, paths: Iterable[tuple[str, bool]], *, native_bytes: bool) -> InputBudgetResult:
    limits = normalize_input_limits(model.input_limits)
    images = files = total = 0
    largest = 0
    try:
        for path, image in paths:
            native_file = not image and model.supports_file_input and classify_reference_attachment(path) in {"text", "document"}
            if not image and not native_file:
                continue
            images += int(image)
            files += int(native_file)
            representation = Path(path)
            if native_bytes and image and any(key in limits for key in ("max_total_bytes", "max_file_bytes")):
                normalized = prepare_vision_image(representation)
                if not normalized.success or normalized.path is None:
                    return InputBudgetResult(False, "Reference image could not be prepared for the selected model")
                representation = normalized.path
            size = representation.stat().st_size if any(key in limits for key in ("max_total_bytes", "max_file_bytes")) else 0
            largest = max(largest, size)
            total += size
    except OSError:
        return InputBudgetResult(False, "An attachment file is unavailable. Remove or replace it before sending.")
    reason = ""
    if images and not model.supports_vision:
        reason = "This model is not configured for image input. Enable supports_vision or choose another model."
    reason_id, reason_values = "", {}
    checks = (
        ("max_images", images, "{model}: {count} images; configured limit {limit}. Keep this draft and reduce references or choose another model."),
        ("max_files", files, "{model}: {count} files; configured limit {limit}. Keep this draft and reduce references or choose another model."),
        ("max_file_bytes", largest, "{model}: largest file is {count} bytes; configured limit {limit}. Keep this draft and reduce references or choose another model."),
        ("max_total_bytes", total, "{model}: {count} input bytes; configured limit {limit}. Keep this draft and reduce references or choose another model."),
    )
    for key, count, template in checks:
        if not reason and key in limits and count > limits[key] and (native_bytes or "bytes" not in key):
            reason_id, reason_values = template, dict(model=model.label, count=count, limit=limits[key])
            reason = reason_id.format(**reason_values)
    return InputBudgetResult(not reason, reason, images, files, total, bool(limits), reason_id, reason_values)
