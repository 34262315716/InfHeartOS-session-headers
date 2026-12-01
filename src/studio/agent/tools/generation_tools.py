"""Image, video, and model generation tools backed by GenerationService."""

from __future__ import annotations

import json
import math
import threading
import time
from ...theme_collections.tool_scope import recheck_approval

from typing import Any, Callable, Iterable
from ...core.source_locations import merge_source_locations

from bpy.app.translations import pgettext_iface as _T

from ...core.exception import TranslatableExceptionMixin
from ...core.tripo_multiview import (
    MULTIVIEW_MODE, NEGATIVE_PROMPT_LIMIT, PROMPT_LIMIT, SINGLE_IMAGE_MODE, TEXT_MODE, VIEW_PARAMETERS,
)
from ...generation import (
    AssetBatchApprovalDetails,
    AssetBatchItem,
    GenerationApprovalAsset,
    GenerationApprovalDetails,
    GenerationApprovalManager,
    GenerationService,
    ImageGenerationRequest,
    MediaGenerationApprovalDetails,
    ModelGenerationRequest,
    PermissionAuthorization,
    VideoGenerationRequest,
)
from .. import run_timeline
from ...permissions import PermissionMode, normalize_permission_mode
from ..mcp import MCPToolResult
from ..outcomes import OutcomeToolResult, snapshot_output_assets
from ..project_context import capture_guard
from ..queued_messages import is_pending_steer
from ..sessions import Session
from .asset_batches import IMAGE_PROMPT, AssetBatch, AssetBatches, AssetRequest, Prepared
from .asset_placement import place_asset
from .call_identity import current_tool_call
from ...core.generation_placeholders import (PLACEHOLDERS, VIEW, Landing, aspect_ratio, board_size, call_row,
                                             call_speaker)
from .capability_registry import CapabilityRegistry
from .main_thread import STATUS_DONE, MainThreadRunner


LIST_GENERATION_MODELS_TOOL = "list_generation_models"
GENERATE_IMAGE_TOOL = "generate_image"
GENERATE_VIDEO_TOOL = "generate_video"
GENERATE_MODEL_TOOL = "generate_model"
GET_GENERATION_TASK_TOOL = "get_generation_task"
IMPORT_GENERATED_MODEL_TOOL = "import_generated_model"
GET_INFHEARTOS_CAPABILITIES_TOOL = "get_infheartos_capabilities"
CREATE_3D_ASSETS_TOOL = "create_3d_assets"
GENERATION_TOOL_NAMES = frozenset(
    {
        LIST_GENERATION_MODELS_TOOL,
        GENERATE_IMAGE_TOOL,
        GENERATE_VIDEO_TOOL,
        GENERATE_MODEL_TOOL,
        GET_GENERATION_TASK_TOOL,
        IMPORT_GENERATED_MODEL_TOOL,
        GET_INFHEARTOS_CAPABILITIES_TOOL,
        CREATE_3D_ASSETS_TOOL,
    }
)
# One call may wait this long for a generation task; a stop or a new user message ends it early.
MAX_WAIT_SECONDS = 600.0
MAX_APPROVAL_WAIT_SECONDS = 90.0
# One create_3d_assets call makes at most this many objects and waits this long for them.
MAX_BATCH_ASSETS = 6
MAX_BATCH_WAIT_SECONDS = 1800.0
_PLACE_TIMEOUT_SECONDS = 120.0
_MAX_ASSET_SIZE = 10000.0
_ASSET_FIELDS = frozenset({"name", "description", "reference_image", "size", "location", "rotation_degrees",
                           "collection"})
_ASSET_FILE_PARAMS = {"assets[].reference_image": {"transport": "path", "accept": ["image/*"]}}
_BATCH_STATUS = {"done": "completed", "cancelled": "cancelled", "interrupted": "running", "timeout": "running"}
_JsonValue = str | int | float | bool | list | dict | None

# H 系列可选参数在审批弹层中的显示名(PROP_TCTX 下有对应翻译)。
_MODEL_EXTRA_PARAM_LABELS = {
    "orientation": "Orientation",
    "texture_alignment": "Texture Alignment",
    "geometry_quality": "Geometry Quality",
    "quad": "Quad Mesh",
    "smart_low_poly": "Smart Low Poly",
    "generate_parts": "Generate Parts",
}


def _model_extra_parameters(request: ModelGenerationRequest) -> tuple[tuple[str, str], ...]:
    """收集显式设置的 H 系列参数, 供审批弹层展示。"""
    pairs: list[tuple[str, str]] = []
    enum_values = (
        ("orientation", request.orientation),
        ("texture_alignment", request.texture_alignment),
        ("geometry_quality", request.geometry_quality),
    )
    for name, value in enum_values:
        if value:
            pairs.append((_MODEL_EXTRA_PARAM_LABELS[name], str(value)))
    flag_values = (
        ("quad", request.quad),
        ("smart_low_poly", request.smart_low_poly),
        ("generate_parts", request.generate_parts),
    )
    for name, enabled in flag_values:
        if enabled:
            pairs.append((_MODEL_EXTRA_PARAM_LABELS[name], "Enable"))
    return tuple(pairs)


def _placeholder_name(text: str, kind: str) -> str:
    """A short name for a placeholder's label from the request's prompt: its first words, or the kind."""
    words = " ".join(str(text or "").split())
    if not words:
        return {"image": "Image", "video": "Video", "splat": "Splat"}.get(kind, "Model")
    return words if len(words) <= 16 else words[:15].rstrip() + "…"


def _model_name_hint(image_path: str) -> str:
    """A model made from a picture is named after the picture's file."""
    name = str(image_path or "").replace("\\", "/").rsplit("/", 1)[-1]
    return name.rsplit(".", 1)[0] if "." in name else name


def _has_pending_steer(session: Session) -> bool:
    """The user sent a message that the running turn takes at its next tool boundary."""
    with session.transcript.lock:
        return any(is_pending_steer(entry) for entry in session.queued_messages)


def _finite_number(value: _JsonValue) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _batch_note(status: str, outcome: str, assets: list[dict]) -> str:
    """What the model should know about a batch result it reads."""
    if outcome == "cancelled":
        return ("The run was stopped, so the remaining steps were cancelled. Submitted tasks keep their cost; "
                "a finished model can still be imported with import_generated_model and its model_task_id.")
    if status == "running":
        waiting = ("A new user message arrived. " if outcome == "interrupted" else "")
        return (waiting + "The objects are still being made and are placed when ready; call create_3d_assets "
                "with only batch_id to wait for them.")
    note = ""
    if any(asset["status"] == "kept" for asset in assets):
        note = ("Objects marked kept were generated but the user removed their placeholder box, so they are in the "
                "asset library, not in the scene; do not place them again. ")
    if any(asset["status"] == "failed" for asset in assets):
        return note + "Objects marked failed were not created; their error says why. The others are placed."
    return note + "Every other object is placed." if note else "Every object is placed."


class GenerationToolError(TranslatableExceptionMixin, ValueError):
    pass


class GenerationTools:
    def __init__(
        self,
        service: GenerationService | None = None,
        approval_manager: GenerationApprovalManager | None = None,
        config: Any | None = None,
        outcome_callback: Callable[[Session, str, list[dict]], None] | None = None,
        main_thread: MainThreadRunner | None = None,
    ) -> None:
        self._service = service
        self._approval_manager = approval_manager
        self._config = config
        self._outcome_callback = outcome_callback
        self._main_thread = main_thread or MainThreadRunner()
        self._batches = AssetBatches()

    @staticmethod
    def handles(tool_name: str) -> bool:
        return tool_name in GENERATION_TOOL_NAMES

    @staticmethod
    def get_file_param_descriptors(tool_name: str) -> dict[str, dict]:
        if tool_name == GENERATE_MODEL_TOOL:
            return {
                name: {
                    "transport": "path",
                    # The service normalizes conversion-capable local images
                    # (BMP/TIFF/TGA/EXR/HDR) before upload.  Accept the image
                    # family here so attachment binding does not reject them
                    # before the normalization layer can run.
                    "accept": ["image/*"],
                }
                for name in ("image_path", "left_view", "back_view", "right_view")
            }
        if tool_name in {GENERATE_IMAGE_TOOL, GENERATE_VIDEO_TOOL}:
            return {
                "reference_images": {
                    "transport": "path",
                    "accept": ["image/*"],
                }
            }
        if tool_name == CREATE_3D_ASSETS_TOOL:
            return {name: dict(descriptor) for name, descriptor in _ASSET_FILE_PARAMS.items()}
        return {}

    @property
    def service(self) -> GenerationService:
        if self._service is None:
            self._service = GenerationService.get_instance()
        return self._service

    @property
    def approval_manager(self) -> GenerationApprovalManager:
        if self._approval_manager is None:
            self._approval_manager = GenerationApprovalManager.get_instance()
        return self._approval_manager

    def routing_mode(self, generation_type: str) -> str:
        if self._config is None:
            return "builtin_first"
        return self._config.generation_route(generation_type)

    @property
    def fallback_mode(self) -> str:
        if self._config is None:
            return "ask"
        return self._config.generation_fallback

    def routing_system_prompt(self) -> str:
        if self._config is None:
            return ""
        return self._config.generation_routing_system_prompt()

    def _selected_model_name(
        self,
        generation_type: str,
        explicit_name: str,
    ) -> str:
        name = explicit_name.strip()
        if name or self._config is None:
            return name
        preferred = self._config.generation_default_model(generation_type)
        if not preferred:
            return ""
        try:
            models = self.service.list_generation_models(generation_type)
        except Exception:
            return ""
        for model in models:
            if preferred in {model.get("model_key"), model.get("model_name")}:
                return str(model.get("model_name") or "")
        return ""

    def _model_parameter(
        self,
        generation_type: str,
        model_name: str,
        parameter: str,
    ) -> dict[str, Any] | None:
        """目标模型的参数定义; model_name 为空时沿用服务端默认模型(与 GenerationService 解析空模型名的顺序一致)。"""
        try:
            models = self.service.list_generation_models(generation_type)
        except Exception:
            return None
        if not models:
            return None
        selected: dict[str, object] | None = None
        if model_name:
            for model in models:
                if model_name in {model.get("model_key"), model.get("model_name")}:
                    selected = model
                    break
        if selected is None:
            selected = next(
                (model for model in models if model.get("is_service_default")),
                models[0],
            )
        parameters = selected.get("parameters")
        if not isinstance(parameters, list):
            return None
        return next(
            (param for param in parameters if isinstance(param, dict) and param.get("name") == parameter),
            None,
        )

    def _generation_parameter_default(
        self,
        generation_type: str,
        model_name: str,
        parameter: str,
        fallback: str,
    ) -> str:
        """按目标模型的参数定义取默认值(如 MiniMax-H3 的 resolution 为 768P 而非 720P)。"""
        param = self._model_parameter(generation_type, model_name, parameter)
        if param is None:
            return fallback
        default = param.get("default")
        if isinstance(default, str) and default:
            return default
        options = param.get("options")
        if isinstance(options, list) and options:
            return str(options[0])
        return fallback

    def _square_aspect_ratio(self, model_name: str) -> str:
        """A square reference image shows a whole object best; otherwise the model's default."""
        param = self._model_parameter("IMAGE_GENERATION", model_name, "aspect_ratio")
        options = param.get("options") if param is not None else None
        if isinstance(options, list) and "1:1" in options:
            return "1:1"
        return self._generation_parameter_default("IMAGE_GENERATION", model_name, "aspect_ratio", "Auto")

    def clear_permission_session(self, session_id: str) -> None:
        if self._approval_manager is None:
            GenerationApprovalManager.clear_session_if_created(session_id)
            return
        self._approval_manager.clear_session(session_id)

    def clear_permission_sessions(self) -> None:
        if self._approval_manager is None:
            GenerationApprovalManager.clear_sessions_if_created()
            return
        self._approval_manager.clear_sessions()

    def reload_permission_policies(self) -> None:
        if self._approval_manager is None:
            GenerationApprovalManager.reload_policies_if_created()
            return
        self._approval_manager.reload_policies()

    def get_openai_tools(
        self,
        _session: Session | None = None,
    ) -> list[dict[str, Any]]:
        reference_images_schema = {
            "type": "array",
            "items": {
                "type": "string",
                "description": _T(
                    "Attachment URI from the user message or a previous generation "
                    "result, or an absolute/user-home-relative local image path."
                ),
            },
        }
        return [
            {
                "type": "function",
                "function": {
                    "name": GET_INFHEARTOS_CAPABILITIES_TOOL,
                    "description": _T(
                        'Read the current InfHeartOS generation capability status. This is a read-only query and never starts a generation job. Use it when the user asks whether InfHeartOS can generate an image, video, or 3D model, or before explaining why a built-in module is temporarily unavailable. The response distinguishes available, unauthorized, not_configured, quota_exhausted, initializing, and failed states; an unavailable state does not mean that the module is absent.'
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": LIST_GENERATION_MODELS_TOOL,
                    "description": _T(
                        "List models exposed by InfHeartOS's built-in image, video, and 3D model modules, including supported parameters, input modes, and prompt_required. This is a catalog query; use get_infheartos_capabilities for login, service, and quota availability before claiming a module is unavailable."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "generation_type": {
                                "type": "string",
                                "enum": [
                                    "IMAGE_GENERATION",
                                    "VIDEO_GENERATION",
                                    "MODEL_GENERATION",
                                ],
                            }
                        },
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": GENERATE_IMAGE_TOOL,
                    "description": _T(
                        "Use InfHeartOS's built-in image generation module to submit an asynchronous text-to-image or reference-guided image generation job. Blender applies saved generation permissions and credit budgets, otherwise asks for approval before spending credits or uploading references. On success, get_generation_task returns reusable attachment URIs that can be passed directly to generate_model."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "prompt": {
                                "type": "string",
                                "description": _T(
                                    "Required when the selected model's prompt_required is true. "
                                    "Omit for prompt-free models such as TRIPO Multiview, "
                                    "which requires exactly one reference image."
                                ),
                            },
                            "reference_images": reference_images_schema,
                            "model_name": {"type": "string"},
                            "action": {
                                "type": "string",
                                "enum": ["generate", "edit"],
                                "default": "generate",
                            },
                            "aspect_ratio": {
                                "type": "string",
                                "default": "Auto",
                            },
                            "resolution": {
                                "type": "string",
                                "default": "1K",
                            },
                        },
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": GENERATE_VIDEO_TOOL,
                    "description": _T(
                        "Use InfHeartOS's built-in video generation module to submit an asynchronous text-to-video or image-to-video generation job. Blender applies saved generation permissions and credit budgets, otherwise asks for approval before spending credits or uploading reference images."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "prompt": {"type": "string"},
                            "reference_images": reference_images_schema,
                            "model_name": {"type": "string"},
                            "reference_strategy": {
                                "type": "string",
                                "enum": ["MultiSource", "StartEndFrame"],
                            },
                            "aspect_ratio": {
                                "type": "string",
                                "description": _T(
                                    "Output aspect ratio. Allowed values depend on "
                                    "the selected model (see list_generation_models); "
                                    "omit it to use the model's default."
                                ),
                            },
                            "resolution": {
                                "type": "string",
                                "description": _T(
                                    "Output resolution. Allowed values depend on "
                                    "the selected model (see list_generation_models); "
                                    "omit it to use the model's default."
                                ),
                            },
                            "duration": {
                                "type": "integer",
                                "minimum": 2,
                                "maximum": 30,
                                "description": _T(
                                    "Duration in seconds. Valid bounds depend on "
                                    "the selected model; check the parameters "
                                    "returned by list_generation_models."
                                ),
                            },
                            "motion": {
                                "type": "string",
                                "enum": ["high", "low"],
                                "description": _T("Motion strength, when supported by the selected model."),
                            },
                        },
                        "required": ["prompt"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": GENERATE_MODEL_TOOL,
                    "description": _T(
                        "Start an asynchronous 3D generation task using a model from list_generation_models. "
                        "Use a prompt for Text, one image_path for Single, or a front image_path and at least "
                        "one named view for Multiview. Blender applies permissions and credit budgets or "
                        "asks for approval. Use get_generation_task to follow the returned task_id."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "model_name": {
                                "type": "string",
                                "description": _T(
                                    "Optional model name from list_generation_models. "
                                    "Omit it to follow the configured service default."
                                ),
                            },
                            "image_path": {
                                "type": "string",
                                "description": _T(
                                    "Attachment URI from the user message or a previous "
                                    "generation result, or an absolute/user-home-relative "
                                    "local image path."
                                ),
                            },
                            "input_mode": {
                                "type": "string",
                                "enum": [SINGLE_IMAGE_MODE, MULTIVIEW_MODE, TEXT_MODE],
                                "description": _T(
                                    "Omit to infer Text from a prompt, Multiview from named views, or Single from one image."
                                ),
                            },
                            "prompt": {
                                "type": "string",
                                "maxLength": PROMPT_LIMIT,
                                "description": _T("Required for Text mode. Describe the 3D model and omit image inputs."),
                            },
                            "negative_prompt": {
                                "type": "string",
                                "maxLength": NEGATIVE_PROMPT_LIMIT,
                                "description": _T("Optional details to avoid in Text mode."),
                            },
                            **{
                                parameter: {
                                    "type": "string",
                                    "description": _T(
                                        "Optional {view} view. Attachment URI or local image path. "
                                        "Supply only when this image's direction is established; "
                                        "do not infer direction from an output index."
                                    ).format(view=view),
                                }
                                for view, parameter in VIEW_PARAMETERS[1:]
                            },
                            "face_limit": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 2000000,
                                "default": 5000,
                                "description": _T(
                                    "Maximum face count. Valid bounds depend on "
                                    "the selected model; check the parameters "
                                    "returned by list_generation_models."
                                ),
                            },
                            "texture_type": {
                                "type": "string",
                                "enum": ["Disable", "Default", "PBR"],
                                "description": _T("Defaults to PBR for Text and Default for image inputs."),
                            },
                            "texture_quality": {
                                "type": "string",
                                "enum": ["standard", "detailed"],
                                "description": _T("Defaults to standard for Text and detailed for image inputs."),
                            },
                            "auto_size": {
                                "type": "string",
                                "enum": ["Disable", "Enable"],
                                "default": "Enable",
                            },
                            "orientation": {
                                "type": "string",
                                "enum": ["default", "align_image"],
                            },
                            "texture_alignment": {
                                "type": "string",
                                "enum": ["original_image", "geometry"],
                            },
                            "geometry_quality": {
                                "type": "string",
                                "enum": ["standard", "detailed"],
                                "description": _T(
                                    "TRIPO H-series models only. 'detailed' "
                                    "enables ultra geometry at extra cost."
                                ),
                            },
                            "quad": {
                                "type": "boolean",
                                "default": False,
                                "description": _T(
                                    "Output a quad mesh instead of triangles. "
                                    "Only for models whose parameters include "
                                    "'quad' (TRIPO H series and P2)."
                                ),
                            },
                            "smart_low_poly": {
                                "type": "boolean",
                                "default": False,
                                "description": _T(
                                    "TRIPO H-series models only. Generate a "
                                    "low-poly model with clean topology."
                                ),
                            },
                            "generate_parts": {
                                "type": "boolean",
                                "default": False,
                                "description": _T(
                                    "TRIPO H-series models only. Generate "
                                    "segmented editable parts; requires "
                                    "texture_type Disable and cannot be combined "
                                    "with quad or smart_low_poly."
                                ),
                            },
                        },
                        "required": [],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": GET_GENERATION_TASK_TOOL,
                    "description": _T(
                        "Return the current state and outputs of an InfHeartOS image, video, or "
                        "model generation task. To wait for the result, pass wait_seconds (up to 600) "
                        "in one call instead of asking repeatedly; the call returns as soon as the task "
                        "finishes, the user sends a new message, or the run stops, and the wait never "
                        "cancels the generation job. When called by the built-in Agent, successful local "
                        "outputs include reusable attachment URIs for every image. Output order does not "
                        "establish camera directions."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task_id": {"type": "string"},
                            "wait_seconds": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": MAX_WAIT_SECONDS,
                                "default": 0,
                            },
                        },
                        "required": ["task_id"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": IMPORT_GENERATED_MODEL_TOOL,
                    "description": _T(
                        "Import the successful model output for a generation task into "
                        "the current Blender scene without entering modal placement. "
                        "Returns the names of all newly imported objects."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": CREATE_3D_ASSETS_TOOL,
                    "description": (
                        f"Make whole 3D objects and place them in the scene, up to {MAX_BATCH_ASSETS} per call. "
                        "For each object this generates a clean reference image from its description (or uses "
                        "reference_image), turns it into a textured 3D model, imports it and places it: bottom "
                        "center at location, largest dimension scaled to size, turned rotation_degrees about Z. "
                        "One approval covers the credits of the whole call. The call waits until every object is "
                        "placed or failed and returns each object's name, dimensions and location. If the user "
                        "sends a message first, it returns early with batch_id while the work continues; call "
                        "again with only batch_id to wait for it."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "assets": {
                                "type": "array",
                                "minItems": 1,
                                "maxItems": MAX_BATCH_ASSETS,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "name": {"type": "string", "description": "Object name in the scene."},
                                        "description": {
                                            "type": "string",
                                            "description": "What the object looks like: shape, parts, materials, "
                                                           "colors and style. Required unless reference_image "
                                                           "is given.",
                                        },
                                        "reference_image": {
                                            "type": "string",
                                            "description": "Optional image of this object to model instead of "
                                                           "generating one: an attachment URI or a local image path.",
                                        },
                                        "size": {
                                            "type": "number",
                                            "minimum": 0.001,
                                            "description": "Largest dimension in meters. Omit to keep the "
                                                           "generated size.",
                                        },
                                        "location": {
                                            "type": "array",
                                            "items": {"type": "number"},
                                            "minItems": 3,
                                            "maxItems": 3,
                                            "description": "Where the bottom center goes, in meters. "
                                                           "Default [0, 0, 0].",
                                        },
                                        "rotation_degrees": {
                                            "type": "number",
                                            "description": "Turn about Z in degrees. Default 0.",
                                        },
                                        "collection": {
                                            "type": "string",
                                            "description": "Collection for the object, created when missing. "
                                                           "Default: the scene collection.",
                                        },
                                    },
                                    "required": ["name"],
                                    "additionalProperties": False,
                                },
                            },
                            "batch_id": {
                                "type": "string",
                                "description": "Wait again for the objects of an earlier call; pass only this.",
                            },
                        },
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def call(
        self,
        session: Session | None,
        tool_name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None,
    ) -> MCPToolResult:
        if tool_name not in GENERATION_TOOL_NAMES:
            return MCPToolResult(
                _T("Unknown internal tool: {tool_name}").format(
                    tool_name=tool_name
                ),
                is_error=True,
            )
        try:
            arguments = self._parse_arguments(arguments_json)
            if cancel.is_set():
                raise GenerationToolError("Tool call cancelled")
            if tool_name == GET_INFHEARTOS_CAPABILITIES_TOOL:
                return self._get_capabilities(arguments)
            if tool_name == LIST_GENERATION_MODELS_TOOL:
                return self._list_models(arguments)
            if tool_name == GENERATE_IMAGE_TOOL:
                return self._generate_image(
                    session,
                    arguments,
                    cancel,
                    timeout,
                )
            if tool_name == GENERATE_VIDEO_TOOL:
                return self._generate_video(
                    session,
                    arguments,
                    cancel,
                    timeout,
                )
            if tool_name == GENERATE_MODEL_TOOL:
                return self._generate_model(
                    session,
                    arguments,
                    cancel,
                    timeout,
                )
            if tool_name == GET_GENERATION_TASK_TOOL:
                return self._get_task(session, arguments, cancel, timeout)
            if tool_name == CREATE_3D_ASSETS_TOOL:
                return self._create_assets(session, arguments, cancel, timeout)
            return self._import_model(arguments, timeout)
        except Exception as exc:
            if isinstance(exc, TranslatableExceptionMixin):
                return MCPToolResult(
                    exc.format_message(_T),
                    is_error=True,
                )
            return MCPToolResult(
                f"{type(exc).__name__}: {_T(str(exc))}",
                is_error=True,
            )

    @staticmethod
    def _parse_arguments(arguments_json: str) -> dict[str, Any]:
        try:
            arguments = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            raise GenerationToolError(
                "Invalid tool arguments (not JSON): {error}",
                error=exc,
            ) from exc
        if not isinstance(arguments, dict):
            raise GenerationToolError(
                "Invalid tool arguments: expected a JSON object"
            )
        return arguments

    def _list_models(
        self,
        arguments: dict[str, Any],
    ) -> MCPToolResult:
        self._reject_extra_arguments(arguments, {"generation_type"})
        generation_type = arguments.get("generation_type", "")
        if not isinstance(generation_type, str):
            raise GenerationToolError("generation_type must be a string")
        try:
            list_models = self.service.list_generation_models
        except AttributeError:
            list_models = self.service.list_media_models
        models = [
            model for model in list_models(generation_type.strip())
            if model.get("generation_type") != "SPLAT_GENERATION"
        ]
        return MCPToolResult(
            json.dumps({"models": models}, ensure_ascii=False)
        )

    def _get_capabilities(self, arguments: dict[str, Any]) -> MCPToolResult:
        """Return a read-only, model-facing snapshot of built-in capabilities."""
        self._reject_extra_arguments(arguments, set())
        return MCPToolResult(
            json.dumps(CapabilityRegistry(service=self.service).as_dict(), ensure_ascii=False)
        )

    def _generate_image(
        self,
        session: Session | None,
        arguments: dict[str, Any],
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        allowed = {
            "prompt",
            "reference_images",
            "model_name",
            "action",
            "aspect_ratio",
            "resolution",
        }
        self._reject_extra_arguments(arguments, allowed)
        prompt = arguments.get("prompt", "")
        if not isinstance(prompt, str):
            raise GenerationToolError("prompt must be a string")
        references = self._reference_images(arguments)
        for key in ("model_name", "action", "aspect_ratio", "resolution"):
            if key in arguments and not isinstance(arguments[key], str):
                raise GenerationToolError("{key} must be a string", key=key)

        model_name = self._selected_model_name(
            "IMAGE_GENERATION",
            arguments.get("model_name", ""),
        )
        prepared = self.service.prepare_image_request(
            ImageGenerationRequest(
                prompt=prompt,
                source_locations=self._generation_sources(session, references),
                reference_images=references,
                model_name=model_name,
                action=arguments.get("action", "generate"),
                aspect_ratio=arguments.get("aspect_ratio", "Auto"),
                resolution=arguments.get("resolution", "1K"),
            )
        )
        parameters: tuple[tuple[str, str], ...] = (
            ("Action", prepared.request.action),
            ("Aspect Ratio", prepared.request.aspect_ratio),
        )
        if prepared.request.resolution is not None:
            parameters += (("Resolution", prepared.request.resolution),)
        authorization = self._approve_media(
            session,
            prepared,
            cancel,
            timeout,
            parameters=parameters,
        )
        try:
            recheck_approval(session, "generate_image", arguments)
            snapshot = self.service.submit_prepared_image(prepared)
        except Exception:
            self._release_authorization(authorization)
            raise
        self._commit_authorization(authorization)
        self._track(session, snapshot.task_id, "image", prompt, aspect=aspect_ratio(prepared.request.aspect_ratio))
        return self._snapshot_result(session, snapshot)

    def _generate_video(
        self,
        session: Session | None,
        arguments: dict[str, Any],
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        allowed = {
            "prompt",
            "reference_images",
            "model_name",
            "reference_strategy",
            "aspect_ratio",
            "resolution",
            "duration",
            "motion",
        }
        self._reject_extra_arguments(arguments, allowed)
        prompt = self._required_string(arguments, "prompt")
        references = self._reference_images(arguments)
        for key in (
            "model_name",
            "reference_strategy",
            "aspect_ratio",
            "resolution",
            "motion",
        ):
            if key in arguments and not isinstance(arguments[key], str):
                raise GenerationToolError("{key} must be a string", key=key)
        duration = arguments.get("duration")
        if duration is not None and (isinstance(duration, bool) or not isinstance(duration, int)):
            raise GenerationToolError("duration must be an integer")

        model_name = self._selected_model_name(
            "VIDEO_GENERATION",
            arguments.get("model_name", ""),
        )
        resolution = arguments.get("resolution") or self._generation_parameter_default(
            "VIDEO_GENERATION",
            model_name,
            "resolution",
            "720P",
        )
        ratio = arguments.get("aspect_ratio") or self._generation_parameter_default(
            "VIDEO_GENERATION",
            model_name,
            "aspect_ratio",
            "adaptive",
        )
        prepared = self.service.prepare_video_request(
            VideoGenerationRequest(
                prompt=prompt,
                source_locations=self._generation_sources(session, references),
                reference_images=references,
                model_name=model_name,
                reference_strategy=arguments.get("reference_strategy"),
                aspect_ratio=ratio,
                resolution=resolution,
                duration=duration,
                motion=arguments.get("motion"),
            )
        )
        authorization = self._approve_media(
            session,
            prepared,
            cancel,
            timeout,
            parameters=(
                ("Reference Strategy", prepared.request.reference_strategy),
                ("Aspect Ratio", prepared.request.aspect_ratio),
                ("Resolution", prepared.request.resolution),
                ("Duration", str(prepared.request.duration)),
            ),
        )
        try:
            recheck_approval(session, "generate_video", arguments)
            snapshot = self.service.submit_prepared_video(prepared)
        except Exception:
            self._release_authorization(authorization)
            raise
        self._commit_authorization(authorization)
        self._track(session, snapshot.task_id, "video", prompt,
                    aspect=aspect_ratio(prepared.request.aspect_ratio, 16. / 9.))
        return self._snapshot_result(session, snapshot)

    def _approve_media(
        self,
        session: Session | None,
        prepared: Any,
        cancel: threading.Event,
        timeout: float | None,
        *,
        parameters: tuple[tuple[str, str], ...],
    ) -> PermissionAuthorization | None:
        authorization = self.approval_manager.request_approval(
            MediaGenerationApprovalDetails(
                generation_type=prepared.generation_type,
                model_name=prepared.request.model_name,
                prompt=prepared.request.prompt,
                assets=tuple(
                    GenerationApprovalAsset(
                        path=image.path.as_posix(),
                        size_bytes=image.size_bytes,
                        mime_type=image.mime_type,
                    )
                    for image in prepared.images
                ),
                estimated_credits=prepared.estimated_credits,
                available_credits=prepared.available_credits,
                parameters=parameters,
            ),
            cancel,
            session_id=self._permission_session_id(session),
            timeout=self._approval_timeout(timeout),
            permission_mode=self._permission_mode(session),
        )
        if cancel.is_set():
            self._release_authorization(authorization)
            raise GenerationToolError("Tool call cancelled")
        return authorization

    def _generate_model(
        self,
        session: Session | None,
        arguments: dict[str, Any],
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        allowed = {
            "model_name",
            "image_path",
            "input_mode",
            "prompt",
            "negative_prompt",
            "left_view",
            "back_view",
            "right_view",
            "face_limit",
            "texture_type",
            "texture_quality",
            "auto_size",
            "orientation",
            "texture_alignment",
            "geometry_quality",
            "quad",
            "smart_low_poly",
            "generate_parts",
        }
        self._reject_extra_arguments(arguments, allowed)
        model_name = arguments.get("model_name", "")
        if not isinstance(model_name, str):
            raise GenerationToolError("model_name must be a string")
        model_name = self._selected_model_name(
            "MODEL_GENERATION",
            model_name,
        )
        face_limit = arguments.get("face_limit", 5000)
        if isinstance(face_limit, bool) or not isinstance(face_limit, int):
            raise GenerationToolError("face_limit must be an integer")
        for key in (
            "image_path",
            "input_mode",
            "prompt",
            "negative_prompt",
            "left_view",
            "back_view",
            "right_view",
            "texture_type",
            "texture_quality",
            "auto_size",
            "orientation",
            "texture_alignment",
            "geometry_quality",
        ):
            if key in arguments and not isinstance(arguments[key], str):
                raise GenerationToolError(
                    "{key} must be a string",
                    key=key,
                )
        for key in ("quad", "smart_low_poly", "generate_parts"):
            if key in arguments and not isinstance(arguments[key], bool):
                raise GenerationToolError(
                    "{key} must be a boolean",
                    key=key,
                )

        image_path = arguments.get("image_path", "")
        input_mode = arguments.get("input_mode", "")
        prompt = arguments.get("prompt", "")
        negative_prompt = arguments.get("negative_prompt", "")
        text_input = input_mode == TEXT_MODE or (not input_mode and bool(prompt or negative_prompt))
        prepared = self.service.prepare_model_request(
            ModelGenerationRequest(
                image_path=image_path,
                source_locations=self._generation_sources(
                    session,
                    (image_path, *(arguments.get(parameter, "") for _view, parameter in VIEW_PARAMETERS[1:])),
                ),
                input_mode=input_mode,
                prompt=prompt,
                negative_prompt=negative_prompt,
                left_view=arguments.get("left_view", ""),
                back_view=arguments.get("back_view", ""),
                right_view=arguments.get("right_view", ""),
                model_name=model_name,
                face_limit=face_limit,
                texture_type=arguments.get("texture_type", "PBR" if text_input else "Default"),
                texture_quality=arguments.get("texture_quality", "standard" if text_input else "detailed"),
                auto_size=arguments.get("auto_size", "Enable"),
                orientation=arguments.get("orientation", ""),
                texture_alignment=arguments.get("texture_alignment", ""),
                geometry_quality=arguments.get("geometry_quality", ""),
                quad=arguments.get("quad", False),
                smart_low_poly=arguments.get("smart_low_poly", False),
                generate_parts=arguments.get("generate_parts", False),
            )
        )
        image = prepared.image
        approval_assets: tuple[GenerationApprovalAsset, ...] = ()
        if image is not None and prepared.request.input_mode == MULTIVIEW_MODE:
            assets_by_path = {asset.path.as_posix(): asset for asset in (image, *prepared.view_images)}
            view_paths = {"reference_images": prepared.request.image_path, **prepared.request.view_paths()}
            approval_assets = tuple(
                GenerationApprovalAsset(
                    path=path,
                    size_bytes=assets_by_path[path].size_bytes,
                    mime_type=assets_by_path[path].mime_type,
                    role=view,
                )
                for view, parameter in VIEW_PARAMETERS
                if (path := view_paths[parameter])
            )
        authorization = self.approval_manager.request_approval(
            GenerationApprovalDetails(
                model_name=prepared.request.model_name,
                image_path=image.path.as_posix() if image is not None else "",
                image_size_bytes=image.size_bytes if image is not None else 0,
                image_mime_type=image.mime_type if image is not None else "",
                estimated_credits=prepared.estimated_credits,
                available_credits=prepared.available_credits,
                face_limit=prepared.request.face_limit,
                texture_type=prepared.request.texture_type,
                texture_quality=prepared.request.texture_quality,
                auto_size=prepared.request.auto_size,
                parameters=_model_extra_parameters(prepared.request),
                assets=approval_assets,
                input_mode=prepared.request.input_mode,
                prompt=prepared.request.prompt,
                negative_prompt=prepared.request.negative_prompt,
            ),
            cancel,
            session_id=self._permission_session_id(session),
            timeout=self._approval_timeout(timeout),
            permission_mode=self._permission_mode(session),
        )
        if cancel.is_set():
            self._release_authorization(authorization)
            raise GenerationToolError("Tool call cancelled")
        try:
            recheck_approval(session, "generate_model", arguments)
            snapshot = self.service.submit_prepared_model(prepared)
        except Exception:
            self._release_authorization(authorization)
            raise
        self._commit_authorization(authorization)
        self._track(session, snapshot.task_id, "model", prompt or _model_name_hint(image_path))
        return self._snapshot_result(session, snapshot)

    def _track(self, session: Session | None, task_id: str, kind: str, label: str, *, aspect: float = 1.) -> None:
        """With the chat's "Generation placeholder" switch on, a placeholder for a single generation: a box for a
        model, an upright board facing the world front for a picture or a clip, at the view's centre beside any
        still working there; the result lands in it when the task succeeds (component/generation_placeholder_view.py)."""
        if session is None or session.__dict__.get("generation_placeholder") is not True or not task_id:
            return
        call = current_tool_call()
        speaker = call_speaker(session, call)
        anchor = VIEW.get()
        height = board_size(anchor.distance) if kind in {"image", "video"} else None
        # It faces the world front (as a dropped board does). The calls of one message share a row: their objects
        # line up left to right (gui/generation_proxies.py).
        row = call_row(session, call)
        PLACEHOLDERS.track(self._permission_session_id(session), task_id, _placeholder_name(label, kind),
                           anchor.centre, kind=kind, size=height, aspect=aspect,
                           actor=str(speaker.get("role_state_id", "")), actor_name=str(speaker.get("name", "")),
                           row=f"{self._permission_session_id(session)}:{row}" if row else "")

    def _create_assets(
        self,
        session: Session | None,
        arguments: dict[str, Any],
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        """Plan, approve and start a batch of whole 3D objects, then wait for it (see asset_batches)."""
        self._reject_extra_arguments(arguments, {"assets", "batch_id"})
        owner = self._permission_session_id(session)
        if "batch_id" in arguments:
            if "assets" in arguments:
                raise GenerationToolError("Pass either assets or batch_id, not both")
            batch_id = self._required_string(arguments, "batch_id")
            batch = self._batches.get(batch_id, owner)
            if batch is None:
                raise GenerationToolError("Unknown asset batch: {batch_id}", batch_id=batch_id)
            batch.watch(cancel)
            return self._wait_for_batch(session, batch, cancel, timeout)

        requests = self._asset_requests(arguments)
        file_unchanged = capture_guard()
        sources = self._generation_sources(session, [request.reference for request in requests if request.reference])
        image_model = self._selected_model_name("IMAGE_GENERATION", "")
        aspect_ratio = self._square_aspect_ratio(image_model)
        images = {
            index: self.service.prepare_image_request(
                ImageGenerationRequest(
                    prompt=IMAGE_PROMPT.format(description=request.description.rstrip(" .。")),
                    source_locations=sources,
                    model_name=image_model,
                    aspect_ratio=aspect_ratio,
                    resolution="1K",
                )
            )
            for index, request in enumerate(requests)
            if not request.reference
        }
        model_name, model_credits, available = self.service.estimate_model_credits(
            ModelGenerationRequest(image_path="", model_name=self._selected_model_name("MODEL_GENERATION", ""))
        )
        models = {
            index: self.service.prepare_model_request(
                ModelGenerationRequest(image_path=request.reference, model_name=model_name, source_locations=sources)
            )
            for index, request in enumerate(requests)
            if request.reference
        }
        costs = [prepared.estimated_credits for prepared in (*images.values(), *models.values())]
        costs += [model_credits] * len(images)
        estimated = None if any(cost is None for cost in costs) else sum(costs)
        authorization = self.approval_manager.request_approval(
            AssetBatchApprovalDetails(
                assets=tuple(
                    AssetBatchItem(name=request.name, description=request.description,
                                   reference_path=request.reference)
                    for request in requests
                ),
                image_model=next((prepared.request.model_name for prepared in images.values()), ""),
                model_model=model_name,
                estimated_credits=estimated,
                available_credits=available,
            ),
            cancel,
            session_id=owner,
            timeout=self._approval_timeout(timeout),
            permission_mode=self._permission_mode(session),
        )
        if cancel.is_set():
            self._release_authorization(authorization)
            raise GenerationToolError("Tool call cancelled")
        if not file_unchanged():
            self._release_authorization(authorization)
            raise GenerationToolError("Another Blender file was opened, so nothing was generated")

        def prepare_model(image_path: str) -> Prepared:
            return self.service.prepare_model_request(
                ModelGenerationRequest(image_path=image_path, model_name=model_name, source_locations=sources)
            )

        def place(objects: list[str], request: AssetRequest) -> dict:
            return self._place(objects, request, file_unchanged)

        def settle(spent: float) -> None:
            if authorization is not None:
                self.approval_manager.settle(authorization, spent)

        holder: list[AssetBatch] = []

        def observe(index: int, stage: str, progress: float, error: str) -> None:
            if holder:
                PLACEHOLDERS.update(holder[0].id, index, stage, progress, error)

        def landing(index: int) -> Landing:
            return PLACEHOLDERS.landing(holder[0].id, index) if holder else Landing()

        batch = AssetBatch(
            self.service,
            requests,
            images=images,
            models=models,
            prepare_model=prepare_model,
            place=place,
            settle=settle,
            file_unchanged=file_unchanged,
            budget=None if estimated is None else float(estimated),
            session_id=owner,
            observe=observe,
            landing=landing,
        )
        holder.append(batch)
        if session is not None and session.__dict__.get("generation_placeholder") is True:
            # The chat's "Generation placeholder" switch: a box in the scene where each model will land.
            speaker = call_speaker(session, current_tool_call())
            for index, request in enumerate(requests):
                # An asset the Agent placed (a location other than the origin) keeps its spot; the rest line up.
                PLACEHOLDERS.add(owner, batch.id, index, request.name, request.location, request.size,
                                 request.rotation_z, actor=str(speaker.get("role_state_id", "")),
                                 actor_name=str(speaker.get("name", "")),
                                 fixed=any(abs(value) > 1e-9 for value in request.location))
        try:
            batch.start(cancel)
        except Exception:
            for item in PLACEHOLDERS.of_batch(batch.id):
                PLACEHOLDERS.drop(item.id)
            self._release_authorization(authorization)
            raise
        self._batches.add(batch)
        return self._wait_for_batch(session, batch, cancel, timeout)

    def _asset_requests(self, arguments: dict[str, Any]) -> list[AssetRequest]:
        items = arguments.get("assets")
        if not isinstance(items, list) or not items:
            raise GenerationToolError("assets must be a non-empty array")
        if len(items) > MAX_BATCH_ASSETS:
            raise GenerationToolError("assets supports at most {limit} objects per call", limit=MAX_BATCH_ASSETS)
        requests: list[AssetRequest] = []
        for index, item in enumerate(items):
            where = f"assets[{index}]"
            if not isinstance(item, dict):
                raise GenerationToolError("{where} must be an object", where=where)
            extra = sorted(set(item) - _ASSET_FIELDS)
            if extra:
                raise GenerationToolError("Unknown fields in {where}: {fields}", where=where, fields=", ".join(extra))
            text: dict[str, str] = {}
            for key in ("name", "description", "reference_image", "collection"):
                value = item.get(key, "")
                if not isinstance(value, str):
                    raise GenerationToolError("{where}.{key} must be a string", where=where, key=key)
                text[key] = value.strip()
            if not text["name"]:
                raise GenerationToolError("{where}.name must be a non-empty string", where=where)
            if not text["description"] and not text["reference_image"]:
                raise GenerationToolError("{where} needs a description or a reference_image", where=where)
            size = item.get("size")
            if size is not None and not (_finite_number(size) and 0 < size <= _MAX_ASSET_SIZE):
                raise GenerationToolError("{where}.size must be a number of meters above 0 and at most {limit}",
                                          where=where, limit=_MAX_ASSET_SIZE)
            location = item.get("location", [0.0, 0.0, 0.0])
            if not isinstance(location, list) or len(location) != 3 or not all(map(_finite_number, location)):
                raise GenerationToolError("{where}.location must be three numbers", where=where)
            rotation = item.get("rotation_degrees", 0.0)
            if not _finite_number(rotation):
                raise GenerationToolError("{where}.rotation_degrees must be a number", where=where)
            requests.append(AssetRequest(
                name=text["name"],
                description=text["description"],
                reference=text["reference_image"],
                size=None if size is None else float(size),
                location=(float(location[0]), float(location[1]), float(location[2])),
                rotation_z=float(rotation),
                collection=text["collection"],
            ))
        return requests

    def _place(self, objects: list[str], request: AssetRequest, file_unchanged: Callable[[], bool]) -> dict:
        """Place one imported asset on Blender's main thread; runs on the batch thread."""
        status, payload = self._main_thread.run(
            lambda: place_asset(objects, name=request.name, size=request.size, location=request.location,
                                rotation_z=request.rotation_z, collection=request.collection,
                                copies=request.copies, box=request.box),
            threading.Event(),
            _PLACE_TIMEOUT_SECONDS,
            context_guard=file_unchanged,
        )
        if status != STATUS_DONE or not isinstance(payload, dict):
            lines = str(payload or status).strip().splitlines()
            raise RuntimeError(lines[-1] if lines else status)
        return payload

    def _wait_for_batch(
        self,
        session: Session | None,
        batch: AssetBatch,
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        limit = MAX_BATCH_WAIT_SECONDS if timeout is None else min(MAX_BATCH_WAIT_SECONDS, max(0.0, float(timeout)))
        outcome = batch.wait(
            cancel,
            time.monotonic() + limit,
            (lambda: _has_pending_steer(session)) if session is not None else (lambda: False),
        )
        assets = batch.snapshot()
        status = _BATCH_STATUS[outcome]
        payload: dict[str, Any] = {"batch_id": batch.id, "status": status, "assets": assets,
                                   "spent_credits": batch.spent}
        if outcome == "interrupted":
            payload["wait_ended_by_user_message"] = True
        elif outcome == "timeout":
            payload["wait_timed_out"] = True
        payload["note"] = _batch_note(status, outcome, assets)
        output_assets: list[dict] = []
        for task in batch.task_payloads():
            found = self._attach_snapshot_outputs(session, task)
            if session is not None and self._outcome_callback is not None:
                self._outcome_callback(session, str(task.get("task_id") or ""), found)
            output_assets.extend(found)
        if batch.report_finished():
            run_timeline.count("generated_assets", sum(asset["status"] == "placed" for asset in assets))
            run_timeline.count("generation_credits", math.ceil(batch.spent))
        failed = status == "completed" and not any(asset["status"] in {"placed", "kept"} for asset in assets)
        return OutcomeToolResult(
            json.dumps(payload, ensure_ascii=False), is_error=failed, output_assets=output_assets,
            outcome_session_id=session.id if session is not None else "",
        )

    @staticmethod
    def _permission_session_id(session: Session | None) -> str:
        if session is None:
            return "builtin-mcp"
        root_id = str(session.root_session_id or "").strip()
        return root_id or str(session.id or "builtin-mcp")

    @staticmethod
    def _permission_mode(session: Session | None) -> str:
        """会话档位; 外部 MCP 客户端(session=None)不接受档位放行。

        Plan 模式逐次审批, 只有完全访问照常沿用档位(完全访问从不弹卡)。
        """

        if session is None:
            return ""
        mode = str(session.permission_mode or "")
        if (
            session.interaction_mode == "plan"
            and normalize_permission_mode(mode) is not PermissionMode.FULL
        ):
            return ""
        return mode

    def _commit_authorization(
        self,
        authorization: PermissionAuthorization | None,
    ) -> None:
        if authorization is None:
            return
        self.approval_manager.commit(authorization)

    def _release_authorization(
        self,
        authorization: PermissionAuthorization | None,
    ) -> None:
        if authorization is None:
            return
        self.approval_manager.release(authorization)

    def _get_task(
        self,
        session: Session | None,
        arguments: dict[str, Any],
        cancel: threading.Event,
        timeout: float | None,
    ) -> MCPToolResult:
        self._reject_extra_arguments(arguments, {"task_id", "wait_seconds"})
        task_id = self._required_string(arguments, "task_id")
        requested_wait = arguments.get("wait_seconds", 0.0)
        if isinstance(requested_wait, bool) or not isinstance(
            requested_wait,
            (int, float),
        ):
            raise GenerationToolError("wait_seconds must be a number")
        requested_wait = float(requested_wait)
        if not math.isfinite(requested_wait) or requested_wait < 0:
            raise GenerationToolError(
                "wait_seconds must be a finite non-negative number"
            )
        wait_limit = MAX_WAIT_SECONDS
        if timeout is not None:
            wait_limit = min(wait_limit, max(0.0, float(timeout)))
        wait_seconds = min(requested_wait, wait_limit)
        deadline = time.monotonic() + wait_seconds

        snapshot = self._service_get_task(task_id)
        user_message = False
        while not snapshot.is_terminal and time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if cancel.wait(min(0.25, max(0.0, remaining))):
                raise GenerationToolError("Tool call cancelled")
            snapshot = self._service_get_task(task_id)
            # A new user message ends the wait so the turn can take it; the job keeps running.
            if session is not None and _has_pending_steer(session):
                user_message = True
                break

        payload = snapshot.to_dict()
        for key in ("progress_message", "error_message"):
            if payload.get(key):
                payload[key] = _T(str(payload[key]))
        payload["wait_timed_out"] = (
            not snapshot.is_terminal
            and not user_message
            and requested_wait > 0
            and time.monotonic() >= deadline
        )
        if user_message and not snapshot.is_terminal:
            payload["wait_ended_by_user_message"] = True
        payload["wait_seconds"] = wait_seconds
        return self._outcome_result(session, payload)

    def _snapshot_result(
        self,
        session: Session | None,
        snapshot: Any,
    ) -> MCPToolResult:
        payload = snapshot.to_dict()
        return self._outcome_result(session, payload)

    def _outcome_result(self, session: Session | None, payload: dict[str, Any]) -> MCPToolResult:
        assets = self._attach_snapshot_outputs(session, payload)
        if session is not None and self._outcome_callback is not None:
            self._outcome_callback(session, str(payload.get("task_id") or ""), assets)
        return OutcomeToolResult(
            json.dumps(payload, ensure_ascii=False), output_assets=assets,
            outcome_session_id=session.id if session is not None else "",
        )

    @staticmethod
    def _generation_sources(session: Session | None, paths: Iterable[str]) -> list[dict]:
        if session is None:
            return []
        with session.transcript.lock:
            values = tuple(session.attachments.values())
            origins = merge_source_locations(*(item.source_locations for item in values if item.path in paths))
            return origins or merge_source_locations(session.run_source_locations or session.source_locations)

    @staticmethod
    def _attach_snapshot_outputs(
        session: Session | None,
        payload: dict[str, Any],
    ) -> list[dict]:
        return snapshot_output_assets(session, payload)

    def _service_get_task(self, task_id: str) -> Any:
        return self.service.get_task(task_id)

    @staticmethod
    def _approval_timeout(timeout: float | None) -> float:
        if timeout is None:
            return MAX_APPROVAL_WAIT_SECONDS
        return min(MAX_APPROVAL_WAIT_SECONDS, max(0.0, float(timeout)))

    @staticmethod
    def _reference_images(arguments: dict[str, Any]) -> tuple[str, ...]:
        value = arguments.get("reference_images", [])
        if not isinstance(value, list):
            raise GenerationToolError("reference_images must be an array")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise GenerationToolError(
                "reference_images entries must be non-empty strings"
            )
        return tuple(item.strip() for item in value)

    def _import_model(
        self,
        arguments: dict[str, Any],
        timeout: float | None,
    ) -> MCPToolResult:
        self._reject_extra_arguments(arguments, {"task_id"})
        task_id = self._required_string(arguments, "task_id")
        placed = PLACEHOLDERS.of_task(task_id)
        if placed is not None and placed.stage == "placed" and placed.placed:
            # The scene placeholder already landed this model where it stood: importing it again would add a copy.
            return MCPToolResult(json.dumps({
                "task_id": task_id, "status": "already_placed", "imported_objects": list(placed.placed),
                "note": "The model is already in the scene where its placeholder stood; move or scale it there "
                        "instead of importing it again."}, ensure_ascii=False))
        import_timeout = 120.0 if timeout is None else max(0.1, float(timeout))
        names = self.service.import_model_result(
            task_id,
            timeout=import_timeout,
        )
        return MCPToolResult(
            json.dumps(
                {
                    "task_id": task_id,
                    "status": "imported",
                    "imported_objects": names,
                },
                ensure_ascii=False,
            )
        )

    @staticmethod
    def _required_string(arguments: dict[str, Any], key: str) -> str:
        value = arguments.get(key)
        if not isinstance(value, str) or not value.strip():
            raise GenerationToolError(
                "{key} must be a non-empty string",
                key=key,
            )
        return value.strip()

    @staticmethod
    def _reject_extra_arguments(
        arguments: dict[str, Any],
        allowed: set[str],
    ) -> None:
        extra = sorted(set(arguments) - allowed)
        if extra:
            raise GenerationToolError(
                "Unknown tool arguments: {arguments}",
                arguments=", ".join(extra),
            )


__all__ = [
    "GenerationTools",
    "LIST_GENERATION_MODELS_TOOL",
    "GENERATE_IMAGE_TOOL",
    "GENERATE_VIDEO_TOOL",
    "GENERATE_MODEL_TOOL",
    "GET_GENERATION_TASK_TOOL",
    "IMPORT_GENERATED_MODEL_TOOL",
    "GET_INFHEARTOS_CAPABILITIES_TOOL",
    "CREATE_3D_ASSETS_TOOL",
]
