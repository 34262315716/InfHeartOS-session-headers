from __future__ import annotations

import copy
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, ClassVar, Protocol, TypeVar, TYPE_CHECKING
from uuid import UUID, uuid4

from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout as RequestsTimeout

from ...timer import Timer
from ..account import Account
from ..account.task_backends import resolve_remote_binding
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..clients.submission_gate import check_submission
from ..clients.task_result_handler import handle_completed_task
from ..config.model_config import ModelConfig, resolve_dynamic_bounds
from ..config.model_registry import ModelRegistry
from ..core.exception import (
    AuthFailedException, ToeknExpiredException, TranslatableExceptionMixin, TranslatableParameterValidationException,
)
from ..core.video_reference_validation import check_video_reference_requirement
from ..core.image_size_validation import (
    check_image_output_options,
    check_image_reference_requirement,
    check_image_size_requirement,
    resolve_image_aspect_ratio,
)
from ..core.tripo_multiview import (
    MULTIVIEW_MODE, SINGLE_IMAGE_MODE, TEXT_MODE,
    check_tripo_reference_requirement, check_tripo_text_prompts,
)
from ..core.local_assets import LocalImageAsset, validate_local_image_path
from ..core.retexture_request import RETEXTURE_ACTION, RETEXTURE_MODEL, TEXTURE_QUALITIES, RetextureRequest, glb_digest
from ..spaces.provenance import capture_if_available
from ..core.media_normalize import normalize_image_reference
from ..core.midjourney_prompt import (
    MIDJOURNEY_PROMPT_OPTIONS,
    STYLE_REFERENCE_IMAGES,
    format_midjourney_prompt,
    is_midjourney_v82,
    style_reference_path,
)
from ..core.model_import import import_model_on_main_thread
from ..core.pricing import PricingKey, PricingService
from ..core.task_spec import TaskSpec
from ..core.source_locations import normalize_source_locations
from ..tasks import Task, TaskManager, UniversalModelTask
from ..inbox.milestones import capture_owner, forget_generation_owner, freeze_generation_owner, record_milestone

if TYPE_CHECKING:
    from ..account.task_auth import TaskAuth
    from ..account.session_scope import SessionScope


IMAGE_GENERATION = "IMAGE_GENERATION"
VIDEO_GENERATION = "VIDEO_GENERATION"
MODEL_GENERATION = "MODEL_GENERATION"
SPLAT_GENERATION = "SPLAT_GENERATION"
GENERATION_TYPES = (
    IMAGE_GENERATION,
    VIDEO_GENERATION,
    MODEL_GENERATION,
    SPLAT_GENERATION,
)


T = TypeVar("T")


class ModelTaskFactory(Protocol):
    def __call__(
        self,
        *,
        model_id: str,
        auth: TaskAuth,
        params: dict[str, Any],
        context: dict[str, Any],
        task_id: str,
        model_config: ModelConfig,
    ) -> Task:
        ...


class MainThreadRunner(Protocol):
    def __call__(
        self,
        function: Callable[..., T],
        *args: Any,
    ) -> T:
        ...


class GenerationServiceError(TranslatableExceptionMixin, RuntimeError):
    pass


class GenerationTaskNotFound(GenerationServiceError):
    pass


@dataclass(frozen=True)
class ModelGenerationRequest:
    image_path: str = ""
    model_name: str = ""
    face_limit: int = 5000
    texture_type: str = "Default"
    texture_quality: str = "detailed"
    auto_size: str = "Enable"
    # H 系列可选参数; 留空/False 表示不提交, 由后端使用默认值。
    orientation: str = ""
    texture_alignment: str = ""
    geometry_quality: str = ""
    quad: bool = False
    smart_low_poly: bool = False
    generate_parts: bool = False
    source_locations: list[dict] = field(default_factory=list)
    left_view: str = ""
    back_view: str = ""
    right_view: str = ""
    input_mode: str = ""
    prompt: str = ""
    negative_prompt: str = ""

    def effective_input_mode(self) -> str:
        if self.input_mode:
            return self.input_mode
        if self.prompt or self.negative_prompt:
            return TEXT_MODE
        return MULTIVIEW_MODE if any(self.view_paths().values()) else SINGLE_IMAGE_MODE

    def validated(self) -> tuple["ModelGenerationRequest", LocalImageAsset | None]:
        if not isinstance(self.model_name, str):
            raise GenerationServiceError("model_name must be a string")
        mode = self.effective_input_mode()
        if not isinstance(self.input_mode, str) or mode not in (SINGLE_IMAGE_MODE, MULTIVIEW_MODE, TEXT_MODE):
            raise GenerationServiceError("Unsupported Tripo input mode.")
        views = self.view_paths()
        if any(not isinstance(path, str) for path in views.values()):
            raise GenerationServiceError("View image paths must be strings")
        has_views = any(views.values())
        if mode == SINGLE_IMAGE_MODE and has_views:
            raise GenerationServiceError("Single input mode cannot include additional view images")
        if mode == TEXT_MODE:
            if self.image_path or has_views:
                raise GenerationServiceError("Text to 3D accepts text without reference images.")
            if self.orientation or self.texture_alignment:
                raise GenerationServiceError("Text to 3D does not use image alignment options.")
            refusal = check_tripo_text_prompts(self.prompt, self.negative_prompt)
            if refusal is not None:
                raise GenerationServiceError(refusal.msgid, **refusal.kwargs)
        elif self.prompt or self.negative_prompt:
            raise GenerationServiceError("Prompts require Text input mode for 3D generation.")
        if isinstance(self.face_limit, bool) or not isinstance(self.face_limit, int):
            raise GenerationServiceError("face_limit must be an integer")
        if self.face_limit < 1:
            raise GenerationServiceError("face_limit must be a positive integer")
        if self.texture_type not in {"Disable", "Default", "PBR"}:
            raise GenerationServiceError(
                "texture_type must be Disable, Default, or PBR"
            )
        if self.texture_quality not in {"standard", "detailed"}:
            raise GenerationServiceError(
                "texture_quality must be standard or detailed"
            )
        if self.auto_size not in {"Disable", "Enable"}:
            raise GenerationServiceError("auto_size must be Disable or Enable")
        if self.orientation and self.orientation not in {"default", "align_image"}:
            raise GenerationServiceError(
                "orientation must be default or align_image"
            )
        if self.texture_alignment and self.texture_alignment not in {
            "original_image",
            "geometry",
        }:
            raise GenerationServiceError(
                "texture_alignment must be original_image or geometry"
            )
        if self.geometry_quality and self.geometry_quality not in {
            "standard",
            "detailed",
        }:
            raise GenerationServiceError(
                "geometry_quality must be standard or detailed"
            )
        for flag_name in ("quad", "smart_low_poly", "generate_parts"):
            if not isinstance(getattr(self, flag_name), bool):
                raise GenerationServiceError(
                    "{parameter} must be a boolean",
                    parameter=flag_name,
                )
        if self.generate_parts:
            if self.texture_type != "Disable":
                raise GenerationServiceError(
                    "generate_parts requires texture_type to be Disable"
                )
            if self.quad or self.smart_low_poly:
                raise GenerationServiceError(
                    "generate_parts cannot be combined with quad or smart_low_poly"
                )

        if mode == TEXT_MODE:
            return replace(
                self,
                model_name=self.model_name.strip(),
                input_mode=mode,
                prompt=self.prompt.strip(),
                negative_prompt=(self.negative_prompt or "").strip(),
            ), None

        normalized_image = normalize_image_reference(self.image_path)
        if not normalized_image.success:
            raise GenerationServiceError(normalized_image.error)
        image = validate_local_image_path(str(normalized_image.path))
        normalized = replace(
            self,
            image_path=image.path.as_posix(),
            model_name=self.model_name.strip(),
            input_mode=mode,
        )
        normalized_views: dict[str, str] = {}
        for view, path in views.items():
            if path:
                normalized_view = normalize_image_reference(path)
                if not normalized_view.success:
                    raise GenerationServiceError(normalized_view.error)
                normalized_views[view] = validate_local_image_path(str(normalized_view.path)).path.as_posix()
        normalized = replace(normalized, **normalized_views)
        return normalized, image

    def view_paths(self) -> dict[str, str]:
        return {"left_view": self.left_view, "back_view": self.back_view, "right_view": self.right_view}

    def optional_params(self) -> dict[str, Any]:
        """仅返回显式设置的可选参数(H 系列)。"""
        params: dict[str, Any] = {}
        for name in ("orientation", "texture_alignment", "geometry_quality"):
            value = getattr(self, name)
            if value:
                params[name] = value
        for name in ("quad", "smart_low_poly", "generate_parts"):
            if getattr(self, name):
                params[name] = True
        return params

    def to_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "face_limit": self.face_limit,
            "texture_type": self.texture_type,
            "texture_quality": self.texture_quality,
            "auto_size": self.auto_size,
        }
        params.update(self.optional_params())
        mode = self.effective_input_mode()
        if mode == TEXT_MODE:
            params["input_mode"] = mode
            params["prompt"] = self.prompt
            if self.negative_prompt:
                params["negative_prompt"] = self.negative_prompt
            return params
        params["reference_images"] = [self.image_path]
        if mode == MULTIVIEW_MODE:
            params["input_mode"] = MULTIVIEW_MODE
            params.update({view: [path] if path else [] for view, path in self.view_paths().items()})
        return params


def _validated_reference_images(
    raw_images: tuple[str, ...] | list[str],
    *,
    limit: int | None,
    deduplicate: bool = True,
    defer_upload_limits: bool = False,
) -> tuple[tuple[str, ...], tuple[LocalImageAsset, ...]]:
    if not isinstance(raw_images, (tuple, list)):
        raise GenerationServiceError("reference_images must be an array")
    if limit is not None and len(raw_images) > limit:
        raise GenerationServiceError(
            "reference_images supports at most {limit} images",
            limit=limit,
        )

    normalized_paths: list[str] = []
    assets: list[LocalImageAsset] = []
    seen_paths: set[str] = set()
    for raw_path in raw_images:
        if not isinstance(raw_path, str):
            raise GenerationServiceError(
                "reference_images entries must be strings"
            )
        normalized = normalize_image_reference(raw_path)
        if not normalized.success:
            raise GenerationServiceError(normalized.error)
        asset = (validate_local_image_path(str(normalized.path), max_size_bytes=None)
                 if defer_upload_limits else validate_local_image_path(str(normalized.path)))
        path = asset.path.as_posix()
        if deduplicate and path in seen_paths:
            continue
        seen_paths.add(path)
        normalized_paths.append(path)
        assets.append(asset)
    return tuple(normalized_paths), tuple(assets)


@dataclass(frozen=True)
class ImageGenerationRequest:
    prompt: str
    reference_images: tuple[str, ...] | list[str] = ()
    model_name: str = ""
    action: str = "generate"
    aspect_ratio: str = "Auto"
    resolution: str | None = "1K"
    source_locations: list[dict] = field(default_factory=list)
    output_format: str | None = None
    background: str | None = None
    raw: bool | None = None
    stylize: int | None = None
    seed: int | str | None = None
    hd: bool | None = None
    tile: bool | None = None
    chaos: int | None = None
    weird: int | None = None
    negative_prompt: str | None = None
    iw: float | None = None
    sref: str | None = None
    sw: int | None = None
    style_reference_images: tuple[str, ...] | list[str] = ()

    def validated(
        self,
        *,
        require_prompt: bool = True,
    ) -> tuple["ImageGenerationRequest", tuple[LocalImageAsset, ...]]:
        if not isinstance(self.prompt, str) or (require_prompt and not self.prompt.strip()):
            raise GenerationServiceError("prompt must be a non-empty string")
        if not isinstance(self.model_name, str):
            raise GenerationServiceError("model_name must be a string")
        if not isinstance(self.action, str) or not self.action.strip():
            raise GenerationServiceError("action must be a non-empty string")
        if not isinstance(self.aspect_ratio, str) or not self.aspect_ratio.strip():
            raise GenerationServiceError("aspect_ratio must be a non-empty string")
        if self.resolution is not None and (not isinstance(self.resolution, str) or not self.resolution.strip()):
            raise GenerationServiceError("resolution must be a non-empty string")
        for key, value in (("output_format", self.output_format), ("background", self.background)):
            if value is not None and not isinstance(value, str):
                raise GenerationServiceError("{key} must be a string", key=key)

        # 参考图上限因模型而异(模板 12 张 / GPT-Image-2.5 16 张), 交给解析出模型后的
        # _validate_configured_media_params 按 reference_images.limit 校验。
        paths, assets = _validated_reference_images(
            self.reference_images,
            limit=None,
        )
        style_paths, style_assets = _validated_reference_images(self.style_reference_images, limit=None)
        return (
            replace(
                self,
                prompt=self.prompt.strip(),
                reference_images=paths,
                style_reference_images=style_paths,
                model_name=self.model_name.strip(),
                action=self.action.strip(),
                aspect_ratio=self.aspect_ratio.strip(),
                resolution=self.resolution.strip() if self.resolution is not None else None,
                source_locations=normalize_source_locations(self.source_locations),
            ),
            assets + style_assets,
        )

    def to_params(self) -> dict[str, Any]:
        params = {
            "prompt": self.prompt,
            "reference_images": list(self.reference_images),
            "aspect_ratio": self.aspect_ratio,
            "__action": self.action,
        }
        if self.resolution is not None:
            params["resolution"] = self.resolution
        if self.output_format is not None:
            params["output_format"] = self.output_format
        if self.background is not None:
            params["background"] = self.background
        if self.style_reference_images:
            params[STYLE_REFERENCE_IMAGES] = list(self.style_reference_images)
        for name, value in (
            ("hd", self.hd),
            ("raw", self.raw),
            ("tile", self.tile),
            ("stylize", self.stylize),
            ("chaos", self.chaos),
            ("weird", self.weird),
            ("seed", str(self.seed) if type(self.seed) is int else self.seed),
            ("negative_prompt", self.negative_prompt),
            ("iw", self.iw),
            ("sref", self.sref),
            ("sw", self.sw),
        ):
            if value is not None:
                params[name] = value
        return params


@dataclass(frozen=True)
class VideoGenerationRequest:
    prompt: str
    reference_images: tuple[str, ...] | list[str] = ()
    model_name: str = ""
    reference_strategy: str | None = None
    aspect_ratio: str = "adaptive"
    resolution: str | None = None
    duration: int | None = None
    source_locations: list[dict] = field(default_factory=list)
    motion: str | None = None

    def validated(
        self,
    ) -> tuple["VideoGenerationRequest", tuple[LocalImageAsset, ...]]:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise GenerationServiceError("prompt must be a non-empty string")
        if not isinstance(self.model_name, str):
            raise GenerationServiceError("model_name must be a string")
        if self.reference_strategy not in {None, "MultiSource", "StartEndFrame"}:
            raise GenerationServiceError(
                "reference_strategy must be MultiSource or StartEndFrame"
            )
        if not isinstance(self.aspect_ratio, str) or not self.aspect_ratio.strip():
            raise GenerationServiceError("aspect_ratio must be a non-empty string")
        if self.resolution is not None and (not isinstance(self.resolution, str) or not self.resolution.strip()):
            raise GenerationServiceError("resolution must be a non-empty string")
        if self.duration is not None and (isinstance(self.duration, bool) or not isinstance(self.duration, int)):
            raise GenerationServiceError("duration must be an integer")
        if self.duration is not None and self.duration <= 0:
            raise GenerationServiceError("duration must be a positive integer")
        if self.motion is not None and (not isinstance(self.motion, str) or not self.motion.strip()):
            raise GenerationServiceError("motion must be a non-empty string")

        # 首尾帧模式结构上最多两张; 多源参考的数量上限因模型而异
        # (Seedance2.5 30 张 / MiniMax-H3 10 张), 交给解析出模型后的
        # _validate_configured_media_params 按 limit / type_limits 校验。
        limit = 2 if self.reference_strategy == "StartEndFrame" else None
        paths, assets = _validated_reference_images(
            self.reference_images,
            limit=limit,
            deduplicate=self.reference_strategy != "StartEndFrame",
            defer_upload_limits=True,
        )
        return (
            VideoGenerationRequest(
                prompt=self.prompt.strip(),
                reference_images=paths,
                model_name=self.model_name.strip(),
                reference_strategy=self.reference_strategy,
                aspect_ratio=self.aspect_ratio.strip(),
                resolution=self.resolution.strip() if self.resolution is not None else None,
                duration=self.duration,
                source_locations=normalize_source_locations(self.source_locations),
                motion=self.motion,
            ),
            assets,
        )

    def to_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "prompt": self.prompt,
            "reference_strategy": self.reference_strategy,
            "aspect_ratio": self.aspect_ratio,
            "resolution": self.resolution,
            "duration": self.duration,
            "__action": "generate",
        }
        target = (
            "start_end_frames"
            if self.reference_strategy == "StartEndFrame"
            else "multi_source_media"
        )
        params[target] = list(self.reference_images)
        if self.motion is not None:
            params["motion"] = self.motion
        return params


@dataclass(frozen=True)
class SplatGenerationRequest:
    image_path: str
    model_seed: int | None = None
    model_name: str = ""
    source_locations: list[dict] = field(default_factory=list)

    def validated(self) -> tuple[SplatGenerationRequest, tuple[LocalImageAsset, ...]]:
        if not isinstance(self.model_name, str):
            raise GenerationServiceError("model_name must be a string")
        if self.model_seed is not None and type(self.model_seed) is not int:
            raise GenerationServiceError("The Gaussian Splat seed must be an integer.")
        paths, assets = _validated_reference_images([self.image_path], limit=1)
        return replace(self, image_path=paths[0], model_name=self.model_name.strip()), assets

    def to_params(self) -> dict[str, list[str] | int | None]:
        return {"reference_images": [self.image_path], "model_seed": self.model_seed}


@dataclass(frozen=True)
class GenerationJob:
    task_id: str
    model_name: str
    created_at: float
    generation_type: str = ""


@dataclass(frozen=True)
class PreparedModelGeneration:
    request: ModelGenerationRequest
    image: LocalImageAsset | None
    estimated_credits: int | float | None
    available_credits: int | float | None
    view_images: tuple[LocalImageAsset, ...] = ()
    scope: SessionScope | None = None


@dataclass(frozen=True)
class PreparedMediaGeneration:
    request: ImageGenerationRequest | VideoGenerationRequest | SplatGenerationRequest
    images: tuple[LocalImageAsset, ...]
    generation_type: str
    estimated_credits: int | float | None
    available_credits: int | float | None
    submit_model_id: str = ""
    scope: SessionScope | None = None


@dataclass(frozen=True)
class GenerationSubmissionContext:
    """An accepted workflow's original routes and credentials, kept only in memory."""

    scope: SessionScope
    registry: ModelRegistry
    auth: dict[str, TaskAuth] = field(repr=False)
    available_credits: int | float | None
    owner_key: str


class GenerationJobRegistry:
    def __init__(self) -> None:
        self._jobs: dict[str, GenerationJob] = {}
        self._lock = threading.RLock()

    def register(self, job: GenerationJob) -> None:
        with self._lock:
            self._jobs[job.task_id] = job

    def unregister(self, task_id: str) -> None:
        with self._lock:
            self._jobs.pop(task_id, None)

    def require(self, task_id: str) -> GenerationJob:
        with self._lock:
            job = self._jobs.get(task_id)
        if not job:
            raise GenerationTaskNotFound(
                "Generation task not found: {task_id}",
                task_id=task_id,
            )
        return job

    def list_jobs(self) -> tuple[GenerationJob, ...]:
        with self._lock:
            return tuple(self._jobs.values())


@dataclass(frozen=True)
class GenerationTaskSnapshot:
    task_id: str
    model_name: str
    status: str
    progress: float
    progress_message: str
    outputs: tuple[tuple[str, str], ...]
    error_message: str
    created_at: float
    started_at: float
    finished_at: float
    generation_type: str = ""
    source_locations: list[dict] = field(default_factory=list)
    local_stage: str = ""

    @property
    def is_terminal(self) -> bool:
        return self.status in {"success", "failed", "cancelled"}

    def get_model_path(self) -> str:
        for mime_type, file_path in self.outputs:
            if mime_type.startswith("model/") or Path(file_path).suffix.lower() in {
                ".glb",
                ".gltf",
                ".fbx",
                ".blend",
            }:
                return file_path
        return ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "model_name": self.model_name,
            "status": self.status,
            "progress": self.progress,
            "progress_message": self.progress_message,
            "outputs": [
                {"mime_type": mime_type, "file_path": file_path}
                for mime_type, file_path in self.outputs
            ],
            "error_message": self.error_message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "generation_type": self.generation_type,
            "is_terminal": self.is_terminal,
            "source_locations": normalize_source_locations(self.source_locations),
            "local_stage": self.local_stage,
        }


class GenerationService:
    """UI-independent facade over the configured model generation pipeline."""

    _INSTANCE: ClassVar["GenerationService | None"] = None
    _INSTANCE_LOCK: ClassVar[threading.Lock] = threading.Lock()

    def __init__(
        self,
        *,
        account: Account | None = None,
        model_registry: ModelRegistry | None = None,
        task_manager: TaskManager | None = None,
        history: StudioHistory | None = None,
        job_registry: GenerationJobRegistry | None = None,
        model_task_factory: ModelTaskFactory | None = None,
        history_item_factory: Callable[[], StudioHistoryItem] | None = None,
        main_thread_runner: MainThreadRunner | None = None,
        pricing_service: PricingService | None = None,
    ) -> None:
        self._account = account
        self._model_registry = model_registry
        self._task_manager = task_manager
        self._history = history
        self._jobs = job_registry or GenerationJobRegistry()
        self._model_task_factory = model_task_factory
        self._history_item_factory = history_item_factory
        self._main_thread_runner = main_thread_runner
        self._pricing_service = pricing_service
        self._claimed_task_ids: set[str] = set()
        self._submission_context: GenerationSubmissionContext | None = None

    def freeze_for_submission(self) -> GenerationService:
        """Bind accepted queued stages without changing the active UI account."""
        if self._submission_context is not None:
            return self
        account = self._account_dependency()
        scope = account.session_scope
        if scope is None:
            raise GenerationServiceError("Account identity is still loading; please try again")
        registry = copy.deepcopy(self._model_registry_dependency())
        auth = {
            model.model_name: account.task_auth(model)
            for model in registry.list_models()
            if model.category in GENERATION_TYPES and check_submission(account, model) is None
        }
        bound = copy.copy(self)
        bound._model_registry = registry
        bound._pricing_service = copy.deepcopy(self._pricing_dependencies()[1])
        bound._submission_context = GenerationSubmissionContext(scope, registry, auth, account.available_credits, capture_owner(account))
        return bound

    def _task_auth(self, model: ModelConfig) -> TaskAuth:
        context = self._submission_context
        if context is None:
            return self._account_dependency().task_auth(model)
        auth = context.auth.get(model.model_name)
        if auth is None:
            raise GenerationServiceError("The original account has no route for this model")
        return auth

    def _submission_scope(self) -> SessionScope | None:
        context = self._submission_context
        return context.scope if context else self._account_dependency().session_scope

    def _available_credits(self) -> int | float | None:
        context = self._submission_context
        return context.available_credits if context else self._account_dependency().available_credits

    def _check_prepared_scope(self, scope: SessionScope | None) -> None:
        if scope != self._submission_scope():
            raise GenerationServiceError("The generation account changed; review this request again")

    @classmethod
    def get_instance(cls) -> "GenerationService":
        if cls._INSTANCE is None:
            with cls._INSTANCE_LOCK:
                if cls._INSTANCE is None:
                    cls._INSTANCE = cls()
        return cls._INSTANCE

    def list_generation_models(
        self,
        generation_type: str = "",
    ) -> list[dict[str, Any]]:
        if generation_type and generation_type not in GENERATION_TYPES:
            raise GenerationServiceError(
                "generation_type must be IMAGE_GENERATION, VIDEO_GENERATION, "
                "MODEL_GENERATION, or SPLAT_GENERATION"
            )
        model_registry = self._model_registry_dependency()
        models = model_registry.list_models(
            category=generation_type or None,
        )
        default_names: dict[str, str] = {}
        for model in models:
            default_names.setdefault(model.category, model.model_name)
        return [
            {
                "model_key": getattr(model, "catalog_key", model.model_id),
                "model_id": model.model_id,
                "model_name": model.model_name,
                "generation_type": model.category,
                "provider": getattr(model, "provider", ""),
                "is_service_default": (
                    default_names.get(model.category) == model.model_name
                ),
                "default_action": model.default_action,
                "actions": list(model.get_available_actions()),
                "prompt_required": (
                    model.category in (IMAGE_GENERATION, VIDEO_GENERATION)
                    and not bool((model.get_parameter("reference_images") or {}).get("multiview_source"))
                ),
                "parameters": [
                    {
                        key: copy.deepcopy(param[key])
                        for key in (
                            "name",
                            "type",
                            "default",
                            "options",
                            "min",
                            "max",
                            "dynamic_bounds",
                            "dynamic_options",
                            "limit",
                            "accept",
                            "type_limits",
                            "multiview_source",
                            "visible_when",
                            "required_when",
                        )
                        if key in param
                    }
                    for param in (model.parameters or [])
                    if isinstance(param, dict) and param.get("name")
                ],
            }
            for model in models
            if model.category in GENERATION_TYPES
        ]

    def list_media_models(self, generation_type: str = "") -> list[dict[str, Any]]:
        """Compatibility alias for callers predating 3D catalog support."""
        return self.list_generation_models(generation_type)

    def submit_image(
        self,
        request: ImageGenerationRequest,
        *,
        show_in_panel: bool = True,
    ) -> GenerationTaskSnapshot:
        prepared = self.prepare_image_request(request)
        return self.submit_prepared_image(prepared, show_in_panel=show_in_panel)

    def prepare_image_request(
        self,
        request: ImageGenerationRequest,
    ) -> PreparedMediaGeneration:
        return self._prepare_media_request(request, IMAGE_GENERATION)

    def submit_prepared_image(
        self,
        prepared: PreparedMediaGeneration,
        *,
        task_id: str = "",
        show_in_panel: bool = True,
    ) -> GenerationTaskSnapshot:
        if prepared.generation_type != IMAGE_GENERATION or not isinstance(
            prepared.request,
            ImageGenerationRequest,
        ):
            raise GenerationServiceError("Prepared request is not image generation")
        self._revalidate_prepared_media(prepared)
        if task_id:
            # Callers may persist an identity before dispatch so interrupted
            # submissions can be reconciled without creating a second job.
            try:
                valid_identity = isinstance(task_id, str) and str(UUID(task_id)) == task_id
            except (ValueError, AttributeError, TypeError):
                valid_identity = False
            if not valid_identity:
                raise GenerationServiceError("Invalid generation task identity")
        return self._run_on_main_thread(self._submit_media_main_thread, prepared, task_id, show_in_panel)

    def submit_video(
        self,
        request: VideoGenerationRequest,
    ) -> GenerationTaskSnapshot:
        prepared = self.prepare_video_request(request)
        return self.submit_prepared_video(prepared)

    def prepare_video_request(
        self,
        request: VideoGenerationRequest,
    ) -> PreparedMediaGeneration:
        return self._prepare_media_request(request, VIDEO_GENERATION)

    def submit_prepared_video(
        self,
        prepared: PreparedMediaGeneration,
    ) -> GenerationTaskSnapshot:
        if prepared.generation_type != VIDEO_GENERATION or not isinstance(
            prepared.request,
            VideoGenerationRequest,
        ):
            raise GenerationServiceError("Prepared request is not video generation")
        self._revalidate_prepared_media(prepared)
        return self._run_on_main_thread(
            self._submit_media_main_thread,
            prepared,
        )

    def submit_model(self, request: ModelGenerationRequest) -> GenerationTaskSnapshot:
        prepared = self.prepare_model_request(request)
        return self.submit_prepared_model(prepared)

    def submit_splat(self, request: SplatGenerationRequest) -> GenerationTaskSnapshot:
        prepared = self._prepare_media_request(request, SPLAT_GENERATION)
        self._revalidate_prepared_media(prepared)
        return self._run_on_main_thread(self._submit_media_main_thread, prepared)

    def prepare_model_request(
        self,
        request: ModelGenerationRequest,
    ) -> PreparedModelGeneration:
        normalized_request, image = request.validated()
        normalized_request = self._with_provenance(normalized_request)
        account = self._account_dependency()
        model_registry, pricing_service = self._pricing_dependencies()
        model_config = self._resolve_generation_model(
            model_registry,
            normalized_request.model_name,
            MODEL_GENERATION,
        )
        self._gate_submission(account, model_config)
        normalized_request = replace(
            normalized_request,
            model_name=model_config.model_name,
        )
        self._validate_configured_model_params(model_config, normalized_request)
        estimated_credits = pricing_service.resolve_model_price(
            model_config.model_name,
            {PricingKey.PARAMS: normalized_request.to_params()},
            model_config,
        )
        return PreparedModelGeneration(
            request=normalized_request,
            image=image,
            estimated_credits=estimated_credits,
            # 报价可以是小数, 与不取整的余额比较
            available_credits=self._available_credits(),
            scope=self._submission_scope(),
            view_images=tuple(validate_local_image_path(path) for path in normalized_request.view_paths().values() if path),
        )

    def estimate_model_credits(
        self,
        request: ModelGenerationRequest,
    ) -> tuple[str, int | float | None, int | float | None]:
        """Price a model generation before its source image exists.

        Returns the resolved model name, the estimated credits (None when the
        price is unknown) and the current balance. Raises like
        ``prepare_model_request`` when the model or the account cannot submit.
        """
        account = self._account_dependency()
        model_registry, pricing_service = self._pricing_dependencies()
        model_config = self._resolve_generation_model(model_registry, request.model_name, MODEL_GENERATION)
        self._gate_submission(account, model_config)
        request = replace(request, model_name=model_config.model_name)
        self._validate_configured_model_params(model_config, request)
        estimated_credits = pricing_service.resolve_model_price(
            model_config.model_name,
            {PricingKey.PARAMS: request.to_params()},
            model_config,
        )
        return model_config.model_name, estimated_credits, self._available_credits()

    def _prepare_media_request(
        self,
        request: ImageGenerationRequest | VideoGenerationRequest | SplatGenerationRequest,
        generation_type: str,
    ) -> PreparedMediaGeneration:
        if isinstance(request, ImageGenerationRequest) and isinstance(request.model_name, str):
            registry = self._model_registry_dependency()
            config = self._resolve_generation_model(registry, request.model_name, generation_type)
            if request.reference_images:
                refusal = check_image_reference_requirement(config, lambda name: name == "reference_images")
                if refusal is not None:
                    raise GenerationServiceError(refusal.msgid, **refusal.kwargs)
            reference_definition = config.get_parameter("reference_images") or {}
            normalized_request, images = request.validated(require_prompt=not reference_definition.get("multiview_source", False))
        elif isinstance(request, VideoGenerationRequest) and isinstance(request.model_name, str):
            registry = self._model_registry_dependency()
            config = self._resolve_generation_model(registry, request.model_name, generation_type)
            defaults = {
                name: value if value is not None else (config.get_parameter(name) or {}).get("default", fallback)
                for name, value, fallback in (
                    ("reference_strategy", request.reference_strategy, "MultiSource"),
                    ("resolution", request.resolution, "720P"),
                    ("duration", request.duration, 4),
                    ("motion", request.motion, None),
                )
            }
            request = replace(request, **defaults)
            normalized_request, images = request.validated()
        else:
            normalized_request, images = request.validated()
        normalized_request = self._with_provenance(normalized_request)
        account = self._account_dependency()
        model_registry, pricing_service = self._pricing_dependencies()
        model_config = self._resolve_generation_model(
            model_registry,
            normalized_request.model_name,
            generation_type,
        )
        self._gate_submission(account, model_config)
        normalized_request = replace(
            normalized_request,
            model_name=model_config.model_name,
        )
        if isinstance(normalized_request, ImageGenerationRequest):
            ratio = resolve_image_aspect_ratio(
                model_config.get_parameter("aspect_ratio") or {}, normalized_request.aspect_ratio,
            )
            resolution = normalized_request.resolution
            if model_config.get_parameter("resolution") is None:
                resolution = None
            normalized_request = replace(normalized_request, aspect_ratio=ratio, resolution=resolution)
        params = normalized_request.to_params()
        action = str(params.get("__action") or model_config.default_action)
        if not model_config.supports_action(action):
            raise GenerationServiceError(
                "Action '{action}' is not supported by model '{model_name}'",
                action=action,
                model_name=model_config.model_name,
            )
        self._validate_configured_media_params(model_config, params)
        estimated_credits = pricing_service.resolve_model_price(
            model_config.model_name,
            {
                PricingKey.MODEL_NAME: model_config.model_name,
                PricingKey.CATEGORY: generation_type,
                PricingKey.ACTION: action,
                PricingKey.RESOLUTION: params.get("resolution", "1K"),
                PricingKey.BATCH_COUNT: 1,
                PricingKey.PARAMS: params,
            },
            model_config,
        )
        return PreparedMediaGeneration(
            request=normalized_request,
            images=images,
            generation_type=generation_type,
            estimated_credits=estimated_credits,
            # 报价可以是小数, 与不取整的余额比较
            available_credits=self._available_credits(),
            scope=self._submission_scope(),
            submit_model_id=(model_registry.resolve_submit_id(model_config.model_name) or model_config.model_id),
        )

    def _with_provenance(
        self, request: ImageGenerationRequest | VideoGenerationRequest | ModelGenerationRequest | SplatGenerationRequest,
    ) -> ImageGenerationRequest | VideoGenerationRequest | ModelGenerationRequest | SplatGenerationRequest:
        sources = normalize_source_locations(request.source_locations)
        if not sources:
            sources = self._run_on_main_thread(capture_if_available)
        return replace(request, source_locations=sources)

    def _gate_submission(self, account: Account, model_config: ModelConfig) -> None:
        """The shared pre-submission refusal, surfaced as this service's error type with the same message."""
        if self._submission_context is not None:
            self._task_auth(model_config)
            return
        refusal = check_submission(account, model_config)
        if refusal is not None:
            raise GenerationServiceError(str(refusal)) from refusal

    @staticmethod
    def _resolve_generation_model(
        model_registry: ModelRegistry,
        requested_name: str,
        generation_type: str,
    ) -> ModelConfig:
        if requested_name:
            try:
                model_config = model_registry.get_model(requested_name)
            except (KeyError, ValueError):
                try:
                    model_config = model_registry.get_model_by_catalog_key(
                        requested_name
                    )
                except (AttributeError, KeyError, ValueError) as catalog_exc:
                    raise GenerationServiceError(
                        "Generation model not found: {model_name}",
                        model_name=requested_name,
                    ) from catalog_exc
            if model_config.category != generation_type:
                raise GenerationServiceError(
                    "Model '{model_name}' does not generate {generation_type}",
                    model_name=requested_name,
                    generation_type=generation_type,
                )
            return model_config

        models = model_registry.list_models(category=generation_type)
        if not models:
            raise GenerationServiceError(
                "No generation model is available for {generation_type}",
                generation_type=generation_type,
            )
        return models[0]

    @staticmethod
    def _validate_configured_model_params(
        model_config: ModelConfig,
        request: ModelGenerationRequest,
    ) -> None:
        """按解析出的 3D 模型配置校验请求参数。

        - face_limit 边界因模型而异(P1: 48~20000, H3: 1~1000000, H3.1: 1~1500000),
          且随 quad/smart_low_poly/geometry_quality 联动(dynamic_bounds);
        - H 系列专属参数(quad/smart_low_poly/...)只允许提交给定义了
          对应参数的模型, 防止 P1 带上 H 参数被后端拒绝。
        """
        face_limit_def = model_config.get_parameter("face_limit") or {}
        request_params = request.to_params()
        if request_params.get("input_mode") == MULTIVIEW_MODE and model_config.get_parameter("input_mode") is None:
            raise GenerationServiceError(
                "Multiview input is not supported by model '{model_name}'",
                model_name=model_config.model_name,
            )
        refusal = check_tripo_reference_requirement(model_config, request_params.get)
        if refusal is not None:
            raise GenerationServiceError(refusal.msgid, **refusal.kwargs)
        minimum, maximum = resolve_dynamic_bounds(face_limit_def, request_params.get)
        if isinstance(minimum, int) and isinstance(maximum, int):
            if not minimum <= request.face_limit <= maximum:
                raise GenerationServiceError(
                    "face_limit must be between {minimum} and {maximum} for model '{model_name}'",
                    minimum=minimum,
                    maximum=maximum,
                    model_name=model_config.model_name,
                )

        for name, value in request.optional_params().items():
            definition = model_config.get_parameter(name)
            if definition is None:
                raise GenerationServiceError(
                    "{parameter} is not supported by model '{model_name}'",
                    parameter=name,
                    model_name=model_config.model_name,
                )
            options = definition.get("options")
            if (
                isinstance(options, list)
                and options
                and not isinstance(value, bool)
                and value not in options
            ):
                raise GenerationServiceError(
                    "{parameter} '{value}' is not supported by model '{model_name}'",
                    parameter=name,
                    value=value,
                    model_name=model_config.model_name,
                )

    @staticmethod
    def _validate_configured_media_params(
        model_config: ModelConfig,
        params: dict[str, Any],
    ) -> None:
        refusal = check_tripo_reference_requirement(model_config, params.get)
        if refusal is not None:
            raise GenerationServiceError(refusal.msgid, **refusal.kwargs)
        refusal = check_image_size_requirement(model_config, params.get)
        if refusal is not None:
            raise GenerationServiceError(refusal.msgid, **refusal.kwargs)
        refusal = check_image_output_options(model_config, params.get)
        if refusal is not None:
            raise GenerationServiceError(refusal.msgid, **refusal.kwargs)
        if model_config.category == IMAGE_GENERATION:
            midjourney = is_midjourney_v82(model_config)
            try:
                style_path = style_reference_path(model_config, params.get(STYLE_REFERENCE_IMAGES))
                if midjourney:
                    format_midjourney_prompt(
                        model_config, params["prompt"], params.get,
                        has_reference_images=bool(params.get("reference_images")),
                        has_style_reference_image=style_path is not None,
                    )
            except TranslatableParameterValidationException as error:
                raise GenerationServiceError(error.msgid, **error.kwargs) from error
            if not midjourney and any(
                params.get(name) is not None and model_config.get_parameter(name) is None
                for name in MIDJOURNEY_PROMPT_OPTIONS
            ):
                raise GenerationServiceError(
                    "Midjourney prompt options are not supported by model '{model_name}'.",
                    model_name=model_config.model_name,
                )
        refusal = check_video_reference_requirement(model_config, params.get)
        if refusal is not None:
            raise GenerationServiceError(refusal.msgid, **refusal.kwargs)
        if params.get("motion") is not None and model_config.get_parameter("motion") is None:
            raise GenerationServiceError("Motion strength is not supported by this model.")
        for param_name in ("aspect_ratio", "resolution", "reference_strategy", "motion"):
            value = params.get(param_name)
            definition = model_config.get_parameter(param_name) or {}
            options = definition.get("options")
            if param_name == "aspect_ratio" and isinstance(value, str) and value.lower() == "auto" and options:
                value = next((option for option in options if option.lower() == "auto"), value)
            if (
                value is not None
                and isinstance(options, list)
                and options
                and value not in options
            ):
                raise GenerationServiceError(
                    "{parameter} '{value}' is not supported by model '{model_name}'",
                    parameter=param_name,
                    value=value,
                    model_name=model_config.model_name,
                )

        duration = params.get("duration")
        if duration is not None:
            definition = model_config.get_parameter("duration") or {}
            minimum = definition.get("min")
            maximum = definition.get("max")
            if isinstance(minimum, (int, float)) and duration < minimum:
                raise GenerationServiceError(
                    "duration must be at least {minimum}",
                    minimum=minimum,
                )
            if isinstance(maximum, (int, float)) and duration > maximum:
                raise GenerationServiceError(
                    "duration must be at most {maximum}",
                    maximum=maximum,
                )

        reference_param = (
            "start_end_frames"
            if params.get("reference_strategy") == "StartEndFrame"
            else "multi_source_media"
            if "multi_source_media" in params
            else "reference_images"
        )
        references = params.get(reference_param) or []
        definition = model_config.get_parameter(reference_param) or {}
        limit = definition.get("limit")
        if isinstance(limit, int) and len(references) > limit:
            raise GenerationServiceError(
                "{parameter} supports at most {limit} assets",
                parameter=reference_param,
                limit=limit,
            )
        # 这条路径的参考素材都经 validate_local_image_path 校验, 全部是图片;
        # 后端只在任务处理阶段校验 type_limits(超限失败并退款), 这里提前拦截。
        type_limits = definition.get("type_limits")
        image_limit = type_limits.get("image") if isinstance(type_limits, dict) else None
        if isinstance(image_limit, int) and len(references) > image_limit:
            raise GenerationServiceError(
                "{parameter} supports at most {limit} images",
                parameter=reference_param,
                limit=image_limit,
            )

    @staticmethod
    def _revalidate_prepared_media(prepared: PreparedMediaGeneration) -> None:
        if isinstance(prepared.request, ImageGenerationRequest):
            _request, current_images = prepared.request.validated(require_prompt=False)
        else:
            _request, current_images = prepared.request.validated()
        expected = {
            image.path.as_posix(): image.sha256
            for image in prepared.images
        }
        current = {
            image.path.as_posix(): image.sha256
            for image in current_images
        }
        if current != expected:
            raise GenerationServiceError(
                "A local reference image changed after generation was approved"
            )

    def submit_prepared_model(
        self,
        prepared: PreparedModelGeneration,
        *,
        task_id: str = "",
    ) -> GenerationTaskSnapshot:
        if prepared.image is not None:
            current_image = validate_local_image_path(prepared.request.image_path)
            if current_image.sha256 != prepared.image.sha256:
                raise GenerationServiceError(
                    "The local image changed after generation was approved"
                )
        for image in prepared.view_images:
            if validate_local_image_path(image.path.as_posix()).sha256 != image.sha256:
                raise GenerationServiceError("A local reference image changed after generation was approved")
        return self._run_on_main_thread(
            self._submit_model_main_thread,
            prepared,
            task_id,
        )

    def get_task(self, task_id: str) -> GenerationTaskSnapshot:
        self._jobs.require(task_id)
        return self._run_on_main_thread(self._snapshot_main_thread, task_id)

    def discard_task(self, task_id: str) -> None:
        """Drop a finished intermediate task from the history; its output files stay on disk."""
        self._run_on_main_thread(self._discard_task_main_thread, task_id)

    def _discard_task_main_thread(self, task_id: str) -> None:
        _account, _registry, _manager, history, _task_factory, _item_factory = self._submission_dependencies()
        scope = self._submission_context.scope if self._submission_context else None
        item = history.find_by_task_id(task_id, scope)
        if item is not None:
            history.remove(item)
        self._jobs.unregister(task_id)

    def tag_task(self, task_id: str, params: dict[str, str | bool]) -> None:
        """Merge ``params`` into a task's spec and save it; its status and outputs stay as they are."""
        self._run_on_main_thread(self._tag_task_main_thread, task_id, params)

    def _tag_task_main_thread(self, task_id: str, params: dict[str, str | bool]) -> None:
        _account, _registry, _manager, history, _task_factory, _item_factory = self._submission_dependencies()
        scope = self._submission_context.scope if self._submission_context else None
        item = history.find_by_task_id(task_id, scope)
        if item is None:
            return
        item.spec.params.update(params)
        history.update_item(item)

    def mark_task_repairing(self, task_id: str, params: dict[str, str | bool] | None = None) -> None:
        """Show a finished image task as being repaired while a local follow-up step reworks it; ``params`` are
        merged into its spec in the same update."""
        self._run_on_main_thread(self._set_task_repairing_main_thread, task_id, True, "", params)

    def finish_task_repair(self, task_id: str, image_path: str = "", params: dict[str, str | bool] | None = None) -> None:
        """End the repair stage; ``image_path`` replaces the task's image when the repair produced one.

        ``params`` are merged into the task's spec in the same saved update, so a tag never lags the image.
        """
        self._run_on_main_thread(self._set_task_repairing_main_thread, task_id, False, image_path, params)

    def fail_task_repair(self, task_id: str, message: str, *, cancelled: bool = False) -> None:
        """End the repair stage as failed (or cancelled), dropping the generated outputs: the follow-up step was the
        point of the task, so its unrepaired image is no result."""
        self._run_on_main_thread(self._fail_task_repair_main_thread, task_id, message, cancelled)

    def _fail_task_repair_main_thread(self, task_id: str, message: str, cancelled: bool) -> None:
        _account, _registry, _manager, history, _task_factory, _item_factory = self._submission_dependencies()
        scope = self._submission_context.scope if self._submission_context else None
        item = history.find_by_task_id(task_id, scope)
        if item is None:
            return
        item.status = item.STATUS_CANCELLED if cancelled else item.STATUS_FAILED
        item.progress = 0.0
        item.progress_message = ""
        item.error_message = message
        item.outputs = []
        history.update_item(item)

    def _set_task_repairing_main_thread(self, task_id: str, repairing: bool, image_path: str,
                                        params: dict[str, str | bool] | None = None) -> None:
        _account, _registry, _manager, history, _task_factory, _item_factory = self._submission_dependencies()
        scope = self._submission_context.scope if self._submission_context else None
        item = history.find_by_task_id(task_id, scope)
        if item is None:
            return
        item.status = item.STATUS_PROCESSING if repairing else item.STATUS_SUCCESS
        item.progress = 0.0
        item.progress_message = item.STAGE_REPAIRING if repairing else ""
        if image_path:
            kept = [output for output in item.outputs if not output[0].startswith("image/")]
            item.outputs = [("image/png", image_path), *kept]
        if params:
            item.spec.params.update(params)
        history.update_item(item)

    def get_existing_task(self, task_id: str) -> GenerationTaskSnapshot:
        """Reconcile a persisted request ID without creating or resubmitting work."""
        return self._run_on_main_thread(self._existing_snapshot_main_thread, task_id)

    def _existing_snapshot_main_thread(self, task_id: str) -> GenerationTaskSnapshot:
        _account, registry, _manager, history, _task_factory, _item_factory = self._submission_dependencies()
        scope = self._submission_context.scope if self._submission_context else None
        item = history.find_by_task_id(task_id, scope)
        if item is None:
            raise GenerationTaskNotFound("Generation task not found: {task_id}", task_id=task_id)
        generation_type = item.spec.generation_type if item.spec is not None else ""
        if generation_type not in GENERATION_TYPES:
            try:
                generation_type = registry.get_model(item.model).category
            except (KeyError, ValueError):
                generation_type = IMAGE_GENERATION
        if generation_type not in GENERATION_TYPES:
            generation_type = IMAGE_GENERATION
        self._jobs.register(GenerationJob(task_id, item.model, float(item.created_at or 0.0), generation_type))
        return self._snapshot_main_thread(task_id)

    def get_model_task(self, task_id: str) -> GenerationTaskSnapshot:
        """Backward-compatible alias for callers from the first model-only API."""
        return self.get_task(task_id)

    def import_model_result(
        self,
        task_id: str,
        *,
        timeout: float = 120.0,
        provider_front: bool = False,
    ) -> list[str]:
        """Import a finished task's model; ``provider_front`` turns a provider GLB to Blender's front."""
        snapshot = self.get_model_task(task_id)
        if snapshot.status != "success":
            raise GenerationServiceError(
                "Generation task is not successful: {task_id} ({status})",
                task_id=task_id,
                status=snapshot.status,
            )
        model_path = snapshot.get_model_path()
        if not model_path:
            raise GenerationServiceError(
                "Generation task has no importable model output: {task_id}",
                task_id=task_id,
            )
        owner_key = capture_owner(self._account_dependency())
        event_id = uuid4().hex
        objects = import_model_on_main_thread(model_path, timeout=timeout, provider_front=provider_front)
        if objects:
            record_milestone(owner_key, "scene_imported", event_id)
        return objects

    def _model_registry_dependency(self) -> ModelRegistry:
        if self._model_registry is None:
            self._model_registry = ModelRegistry.get_instance()
        return self._model_registry

    def _submission_dependencies(
        self,
    ) -> tuple[
        Account,
        ModelRegistry,
        TaskManager,
        StudioHistory,
        ModelTaskFactory,
        Callable[[], StudioHistoryItem],
    ]:
        account = self._account_dependency()
        if self._model_registry is None:
            self._model_registry = ModelRegistry.get_instance()
        task_manager = self._task_manager or TaskManager.get_instance()
        if self._model_task_factory is None:
            self._model_task_factory = UniversalModelTask
        if self._history is None or self._history_item_factory is None:
            self._history = self._history or StudioHistory.get_instance()
            self._history_item_factory = (
                self._history_item_factory or StudioHistoryItem
            )
        return (
            account,
            self._model_registry,
            task_manager,
            self._history,
            self._model_task_factory,
            self._history_item_factory,
        )

    def _account_dependency(self) -> Account:
        if self._account is None:
            self._account = Account.get_instance()
        return self._account

    def _pricing_dependencies(self) -> tuple[ModelRegistry, PricingService]:
        self._model_registry_dependency()
        if self._pricing_service is None:
            self._pricing_service = PricingService.get_instance()
        return self._model_registry, self._pricing_service

    def _run_on_main_thread(
        self,
        function: Callable[..., T],
        *args: Any,
    ) -> T:
        if self._main_thread_runner:
            return self._main_thread_runner(function, *args)
        return Timer.wait_run(function)(*args)

    def _submit_model_main_thread(
        self,
        prepared: PreparedModelGeneration,
        task_id: str = "",
    ) -> GenerationTaskSnapshot:
        (
            account,
            model_registry,
            task_manager,
            history,
            model_task_factory,
            history_item_factory,
        ) = self._submission_dependencies()
        self._check_prepared_scope(prepared.scope)
        request = prepared.request
        model_config = model_registry.get_model(request.model_name)
        self._gate_submission(account, model_config)
        if model_config.category != MODEL_GENERATION:
            raise GenerationServiceError(
                "Model '{model_name}' does not generate {generation_type}",
                model_name=request.model_name,
                generation_type=MODEL_GENERATION,
            )
        if request.input_mode == TEXT_MODE:
            self._validate_configured_model_params(model_config, request)
        model_id = (
            model_registry.resolve_submit_id(request.model_name)
            or model_config.model_id
        )
        if not model_id:
            raise GenerationServiceError(
                "Generation model has no submit ID: {model_name}",
                model_name=request.model_name,
            )
        params = request.to_params()
        if prepared.image is not None:
            params["__approved_local_image_sha256"] = prepared.image.sha256
            if prepared.view_images:
                params["__approved_local_asset_sha256"] = {
                    image.path.as_posix(): image.sha256 for image in (prepared.image, *prepared.view_images)
                }
        task_id = task_id or str(uuid4())
        if history.find_by_task_id(task_id) is not None:
            raise GenerationServiceError("Generation task already exists: {task_id}", task_id=task_id)
        task = model_task_factory(
            model_id=model_id,
            auth=self._task_auth(model_config),
            model_config=model_config,
            params=params,
            context={},
            task_id=task_id,
        )
        self._register_task_callbacks(task)

        item = history_item_factory()
        item.task_id = task_id
        item.scope = task.auth.scope
        item.model = request.model_name
        item.created_at = time.time()
        item.started_at = item.created_at
        item.status = item.STATUS_PREPARING
        item.spec = TaskSpec(
            model_name=request.model_name,
            channel=model_config.channel,
            source_locations=normalize_source_locations(request.source_locations),
            model_id=model_id,
            action=model_config.default_action,
            generation_type=model_config.get_action_output_type(
                model_config.default_action
            ),
            params={
                key: copy.deepcopy(value)
                for key, value in params.items()
                if key not in ("__approved_local_image_sha256", "__approved_local_asset_sha256")
            },
        )

        job = GenerationJob(
            task_id=task_id,
            model_name=request.model_name,
            created_at=item.created_at,
            generation_type=MODEL_GENERATION,
        )
        history.add(item)
        self._jobs.register(job)
        freeze_generation_owner(task_id, self._submission_context.owner_key if self._submission_context else capture_owner(account))
        try:
            task_manager.submit_task(task)
        except Exception:
            forget_generation_owner(task_id)
            self._jobs.unregister(task_id)
            history.remove(item)
            raise
        return self._snapshot_main_thread(task_id)

    def _submit_media_main_thread(
        self,
        prepared: PreparedMediaGeneration,
        task_id: str = "",
        show_in_panel: bool = True,
    ) -> GenerationTaskSnapshot:
        account, model_registry, _, history, _, _ = self._submission_dependencies()
        if task_id and (task_id in self._claimed_task_ids or history.find_by_task_id(task_id) is not None
                        or any(job.task_id == task_id for job in self._jobs.list_jobs())):
            raise GenerationServiceError("Generation task already exists; inspect its status instead of submitting again")
        self._check_prepared_scope(prepared.scope)
        request = prepared.request
        model_config = model_registry.get_model(request.model_name)
        self._gate_submission(account, model_config)
        if model_config.category != prepared.generation_type:
            raise GenerationServiceError(
                "Model '{model_name}' does not generate {generation_type}",
                model_name=request.model_name,
                generation_type=prepared.generation_type,
            )
        model_id = (
            model_registry.resolve_submit_id(request.model_name)
            or model_config.model_id
        )
        if not model_id:
            raise GenerationServiceError(
                "Generation model has no submit ID: {model_name}",
                model_name=request.model_name,
            )
        if prepared.submit_model_id and prepared.submit_model_id != model_id:
            raise GenerationServiceError("The model service changed after review; review this request again")

        params = request.to_params()
        params["__approved_local_asset_sha256"] = {
            image.path.as_posix(): image.sha256
            for image in prepared.images
        }
        return self._queue_generation_main_thread(model_config, model_id, request.model_name, params,
                                                  request.source_locations, prepared.generation_type, task_id, show_in_panel,
                                                  estimated_cost=prepared.estimated_credits if isinstance(request, SplatGenerationRequest) else None)

    def submit_retexture(self, request: RetextureRequest, scope: SessionScope, task_id: str,
                         source_locations: list[dict]) -> GenerationTaskSnapshot:
        """Create a relay task; its binding, status and downloads use the ordinary DCC history flow."""
        return self._run_on_main_thread(self._submit_retexture_main_thread, request, scope, task_id, source_locations)

    def _submit_retexture_main_thread(self, request: RetextureRequest, scope: SessionScope, task_id: str,
                                      source_locations: list[dict]) -> GenerationTaskSnapshot:
        self._check_prepared_scope(scope)
        config = ModelConfig({
            "modelId": "TRIPO-TEXTURE", "modelName": RETEXTURE_MODEL, "category": MODEL_GENERATION, "provider": "tripo",
            "endpoint": {"auth": "tripo", "base_url": "{tripo_api_base_url}", "entry": "models/texture",
                         "method": "POST", "request_builder": "TripoTextureBuilder", "response_parser": "TripoV3TaskParser"},
            "actions": {RETEXTURE_ACTION: {"output_type": MODEL_GENERATION}}, "default_action": RETEXTURE_ACTION,
            "parameters": [],
        })
        self._gate_submission(self._account_dependency(), config)
        params = request.params()
        estimated_credits = TEXTURE_QUALITIES[params["texture_quality"]].credits
        credits = self._available_credits()
        if scope is None or credits is None or credits < estimated_credits:
            raise GenerationServiceError("An available Tripo balance of at least {credits} credits is required",
                                         credits=estimated_credits)
        if glb_digest(Path(request.source_path), for_upload=not request.source_task) != request.source_digest:
            raise GenerationServiceError("The model changed after the texture quote")
        for reference in request.guidance.references:
            if validate_local_image_path(reference.path).sha256 != reference.sha256:
                raise GenerationServiceError("The reference image changed after the texture quote")
        return self._queue_generation_main_thread(config, config.model_id, RETEXTURE_MODEL, params,
                                                  source_locations, MODEL_GENERATION, task_id, True,
                                                  estimated_cost=estimated_credits)

    def _queue_generation_main_thread(self, model_config: ModelConfig, model_id: str, model_name: str,
                                      params: dict, source_locations: list[dict], generation_type: str,
                                      task_id: str, show_in_panel: bool, *,
                                      estimated_cost: int | float | None = None) -> GenerationTaskSnapshot:
        account, _, task_manager, history, model_task_factory, history_item_factory = self._submission_dependencies()
        task_id = task_id or str(uuid4())
        if task_id in self._claimed_task_ids or history.find_by_task_id(task_id) is not None:
            raise GenerationServiceError("Generation task already exists; inspect its status instead of submitting again")
        task = model_task_factory(
            model_id=model_id,
            auth=self._task_auth(model_config),
            model_config=model_config,
            params=params,
            context={},
            task_id=task_id,
        )
        self._register_task_callbacks(task)

        item = history_item_factory()
        item.task_id = task_id
        item.scope = task.auth.scope
        item.model = model_name
        item.created_at = time.time()
        item.started_at = item.created_at
        item.status = item.STATUS_PREPARING
        item.show_in_panel = show_in_panel
        if estimated_cost is not None:
            item.estimated_cost = estimated_cost
        action = str(params.get("__action") or model_config.default_action)
        item.spec = TaskSpec(
            model_name=model_name,
            channel=model_config.channel,
            source_locations=normalize_source_locations(source_locations),
            model_id=model_id,
            action=action,
            generation_type=model_config.get_action_output_type(action),
            params={
                key: copy.deepcopy(value)
                for key, value in params.items()
                if key != "__action"
                and not key.startswith("__approved_local_")
            },
        )

        job = GenerationJob(
            task_id=task_id,
            model_name=model_name,
            created_at=item.created_at,
            generation_type=generation_type,
        )
        history.add(item)
        self._jobs.register(job)
        freeze_generation_owner(task_id, self._submission_context.owner_key if self._submission_context else capture_owner(account))
        self._claimed_task_ids.add(task_id)
        try:
            task_manager.submit_task(task)
        except Exception:
            forget_generation_owner(task_id)
            self._jobs.unregister(task_id)
            history.remove(item)
            raise
        return self._snapshot_main_thread(task_id)

    def _register_task_callbacks(self, task: Task) -> None:
        task.register_callback("state_changed", self._on_task_state_changed)
        task.register_callback("progress_updated", self._on_task_progress)
        task.register_callback("cancelled", self._on_task_cancelled)
        task.register_callback("failed", self._on_task_failed)
        task.register_callback("completed", self._on_task_completed)

    def _on_task_state_changed(self, event_data: dict[str, Any]) -> None:
        task = event_data["task"]
        state = event_data["new_state"]
        state_value = getattr(state, "value", str(state))
        account, _, _, history, _, _ = self._submission_dependencies()
        item = history.find_by_task_id(task.task_id, task.auth.scope)
        if not item:
            return
        if state_value == "preparing":
            item.status = item.STATUS_PREPARING
        elif state_value == "running":
            item.status = item.STATUS_RUNNING
        elif state_value == "processing":
            item.status = item.STATUS_PROCESSING
        elif state_value == "submitted":
            item.status = item.STATUS_SUBMITTED
            # 按本地 id 轮询; Tripo 中转任务另带远端生成的 task_id 与任务种类, 由插件后端代查
            result = task.result
            binding = resolve_remote_binding(
                task.task_id, result.metadata if result is not None else {}
            )
            history.bind_remote_task(item, binding)
            history.update_item(item)
            account.add_task_queries_to_fetch_status_threaded([item.query], binding.backend)
            account.fetch_credits()

    def _on_task_progress(self, event_data: dict[str, Any]) -> None:
        task = event_data["task"]
        progress = event_data["progress"]
        _, _, _, history, _, _ = self._submission_dependencies()
        item = history.find_by_task_id(task.task_id, task.auth.scope)
        if not item:
            return
        item.progress = progress["percentage"]
        item.progress_message = progress.get("message", "")
        item.elapsed_time = task.get_elapsed_time()

    def _on_task_cancelled(self, event_data: dict[str, Any]) -> None:
        task = event_data["task"]
        forget_generation_owner(task.task_id)
        _, _, _, history, _, _ = self._submission_dependencies()
        item = history.find_by_task_id(task.task_id, task.auth.scope)
        if not item:
            return
        item.status = item.STATUS_CANCELLED
        item.finished_at = time.time()
        history.update_item(item)

    def _on_task_failed(self, event_data: dict[str, Any]) -> None:
        task = event_data["task"]
        result = event_data["result"]
        account, _, _, history, _, _ = self._submission_dependencies()
        item = history.find_by_task_id(task.task_id, task.auth.scope)
        if not item:
            return
        if isinstance(result.error, (RequestsConnectionError, RequestsTimeout)):
            item.status = item.STATUS_UNKNOWN
            item.error_message = (
                "Network error, syncing task status in background..."
            )
            account.add_task_queries_to_fetch_status_threaded([item.query], item.backend)
        else:
            item.status = item.STATUS_FAILED
            item.error_message = result.error_message or str(result.error or "")
            item.finished_at = time.time()
        if isinstance(result.error, (AuthFailedException, ToeknExpiredException)):
            account.reject_scope(task.auth.scope, task.auth.backend.fingerprint, result.error)
        history.update_item(item)
        account.fetch_credits()

    def _on_task_completed(self, event_data: dict[str, Any]) -> None:
        _, _, _, history, _, _ = self._submission_dependencies()
        handle_completed_task(event_data, history)

    def _snapshot_main_thread(self, task_id: str) -> GenerationTaskSnapshot:
        account, _, _, history, _, _ = self._submission_dependencies()
        scope = self._submission_context.scope if self._submission_context else None
        item = history.find_by_task_id(task_id, scope)
        if not item:
            raise GenerationTaskNotFound(
                "Generation task not found: {task_id}",
                task_id=task_id,
            )
        progress = float(item.progress or 0.0)
        if progress > 1.0:
            progress /= 100.0
        get_local_task = getattr(getattr(account, "task_history", None), "get_task", None)
        # Account 侧按本地请求 id 索引
        local_task = None
        if callable(get_local_task):
            local_task = get_local_task(item.task_id, item.scope) if item.scope is not None else get_local_task(item.task_id)
        generation_type = str(getattr(item.spec, "generation_type", "") or "")
        if generation_type not in GENERATION_TYPES:
            generation_type = self._jobs.require(task_id).generation_type
        return GenerationTaskSnapshot(
            task_id=item.task_id,
            model_name=item.model,
            status=item.status,
            local_stage=str(getattr(local_task, "local_stage", "") or ""),
            progress=max(0.0, min(1.0, progress)),
            progress_message=item.progress_message,
            outputs=tuple(
                (str(mime_type), str(file_path))
                for mime_type, file_path in item.outputs
            ),
            error_message=item.error_message,
            created_at=float(item.created_at or 0.0),
            started_at=float(item.started_at or 0.0),
            finished_at=float(item.finished_at or 0.0),
            source_locations=normalize_source_locations(getattr(item.spec, "source_locations", ())),
            generation_type=generation_type,
        )
