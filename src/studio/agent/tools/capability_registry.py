"""Read-only capability facts exposed by InfHeartOS generation tools.

The registry deliberately contains product capabilities even when a capability is
temporarily unavailable.  Consumers can therefore distinguish "not configured"
or "not logged in" from a missing feature instead of guessing from the current
tool list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


STATUS_AVAILABLE = "available"
STATUS_UNAUTHORIZED = "unauthorized"
STATUS_NOT_CONFIGURED = "not_configured"
STATUS_QUOTA_EXHAUSTED = "quota_exhausted"
STATUS_INITIALIZING = "initializing"
STATUS_FAILED = "failed"


@dataclass(frozen=True)
class CapabilityDefinition:
    """Static product contract for one InfHeartOS capability."""

    capability_id: str
    display_name: str
    aliases: tuple[str, ...]
    tool: str
    generation_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class CapabilitySnapshot:
    """A static definition plus the current local availability state."""

    capability_id: str
    display_name: str
    aliases: tuple[str, ...]
    tool: str
    generation_type: str
    status: str
    reason: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    model_count: int = 0
    models: tuple[dict[str, Any], ...] = ()
    installed: bool = True
    reason_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe data for the Agent/MCP response."""

        return {
            "id": self.capability_id,
            "name": self.display_name,
            "display_name": self.display_name,
            "aliases": list(self.aliases),
            "tool": self.tool,
            "generation_type": self.generation_type,
            "status": self.status,
            "reason": self.reason,
            # Keep an explicit Chinese field for model-facing consumers.  The
            # existing ``reason`` remains the canonical human-readable value.
            "reason_zh": self.reason,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "model_count": self.model_count,
            "installed": self.installed,
            "available": self.status == STATUS_AVAILABLE,
            "reason_code": self.reason_code,
            "models": [
                {key: model[key] for key in ("model_key", "model_id", "model_name", "provider") if key in model}
                for model in self.models
            ],
        }


CAPABILITY_DEFINITIONS: tuple[CapabilityDefinition, ...] = (
    CapabilityDefinition(
        capability_id="image_generation",
        display_name="图像生成",
        aliases=("生图", "生成图片", "画一张", "图像编辑", "图片生成", "image generation", "text to image"),
        tool="generate_image",
        generation_type="IMAGE_GENERATION",
        inputs=("text", "reference_image", "video_frame", "scene_capture"),
        outputs=("image",),
    ),
    CapabilityDefinition(
        capability_id="video_generation",
        display_name="视频生成",
        aliases=("生视频", "生成视频", "图生视频", "让图片动起来", "video generation", "image to video"),
        tool="generate_video",
        generation_type="VIDEO_GENERATION",
        inputs=("text", "reference_image", "start_end_frames"),
        outputs=("video",),
    ),
    CapabilityDefinition(
        capability_id="model_generation",
        display_name="模型生成",
        aliases=("生模型", "生成模型", "转3D", "图片转模型", "生成3D", "文生3D", "3D model", "image to 3D", "text to 3D"),
        tool="generate_model",
        generation_type="MODEL_GENERATION",
        inputs=("text", "image", "reference_image"),
        outputs=("model",),
    ),
)


class CapabilityRegistry:
    """Build a fresh, read-only capability snapshot from local service state.

    ``service`` is intentionally duck-typed so the registry stays usable in
    unit tests and by lightweight callers.  It only reads ``list_generation_models``
    and the account's current authentication state; no generation request or
    network refresh is initiated by this class.
    """

    def __init__(
        self,
        service: Any | None = None,
        account: Any | None = None,
        definitions: Iterable[CapabilityDefinition] = CAPABILITY_DEFINITIONS,
    ) -> None:
        self._service = service
        self._account = account
        self._definitions = tuple(definitions)

    def snapshot(self) -> tuple[CapabilitySnapshot, ...]:
        account = self._resolve_account()
        return tuple(self._snapshot_definition(definition, account) for definition in self._definitions)

    def as_dict(self) -> dict[str, Any]:
        account = self._account_state(self._resolve_account())
        return {
            "product": "InfHeartOS",
            "read_only": True,
            "capabilities": [item.to_dict() for item in self.snapshot()],
            "account": account,
        }

    def _resolve_account(self) -> Any | None:
        if self._account is not None:
            return self._account
        bound = getattr(self._service, "_account", None)
        if bound is not None:
            self._account = bound
            return bound
        dependency = getattr(self._service, "_account_dependency", None)
        if callable(dependency):
            try:
                self._account = dependency()
            except Exception:
                return None
        return self._account

    def _snapshot_definition(
        self,
        definition: CapabilityDefinition,
        account: Any | None,
    ) -> CapabilitySnapshot:
        models: list[dict[str, Any]] = []
        reason_code = ""
        if self._service is None:
            status, reason, reason_code = STATUS_INITIALIZING, "生成服务尚未初始化", "service_not_ready"
        else:
            # Authentication is independent from the model catalog.  Check it
            # first so an unauthenticated account never gets misreported as a
            # missing module merely because the live catalog is hidden.
            if account is not None and getattr(account, "tripo_available", None) is False:
                status, reason, reason_code = (
                    STATUS_INITIALIZING,
                    "当前区域的 Tripo 生成服务不可用",
                    "tripo_unavailable",
                )
                return CapabilitySnapshot(
                    capability_id=definition.capability_id,
                    display_name=definition.display_name,
                    aliases=definition.aliases,
                    tool=definition.tool,
                    generation_type=definition.generation_type,
                    status=status,
                    reason=reason,
                    inputs=definition.inputs,
                    outputs=definition.outputs,
                    model_count=0,
                    models=(),
                    reason_code=reason_code,
                )
            if account is not None and not bool(getattr(account, "logged_in", False)):
                status, reason, reason_code = (
                    STATUS_UNAUTHORIZED,
                    "需要登录后才能使用",
                    "login_required",
                )
                return CapabilitySnapshot(
                    capability_id=definition.capability_id,
                    display_name=definition.display_name,
                    aliases=definition.aliases,
                    tool=definition.tool,
                    generation_type=definition.generation_type,
                    status=status,
                    reason=reason,
                    inputs=definition.inputs,
                    outputs=definition.outputs,
                    model_count=0,
                    models=(),
                    reason_code=reason_code,
                )
            try:
                list_models = getattr(self._service, "list_generation_models", None)
                if not callable(list_models):
                    list_models = getattr(self._service, "list_media_models")
                result = list_models(definition.generation_type)
                models = [item for item in (result or []) if isinstance(item, dict)]
            except Exception as exc:
                status, reason, reason_code = STATUS_FAILED, str(exc) or "生成服务不可用", "service_error"
            else:
                if not models:
                    status, reason, reason_code = STATUS_NOT_CONFIGURED, "尚未配置可用模型", "no_model"
                elif account is None:
                    status, reason, reason_code = STATUS_INITIALIZING, "账户状态尚未初始化", "account_not_ready"
                elif getattr(account, "credits", None) is not None and not bool(getattr(account, "credits_loading", False)):
                    try:
                        if float(account.credits) <= 0:
                            status, reason, reason_code = STATUS_QUOTA_EXHAUSTED, "当前没有可用积分", "insufficient_credits"
                        else:
                            status, reason, reason_code = STATUS_AVAILABLE, "", ""
                    except (TypeError, ValueError):
                        status, reason, reason_code = STATUS_AVAILABLE, "", ""
                elif getattr(account, "services_connected", None) is False:
                    status, reason, reason_code = STATUS_INITIALIZING, "生成服务尚未就绪", "service_not_ready"
                else:
                    status, reason, reason_code = STATUS_AVAILABLE, "", ""
        model_count = len(models)
        return CapabilitySnapshot(
            capability_id=definition.capability_id,
            display_name=definition.display_name,
            aliases=definition.aliases,
            tool=definition.tool,
            generation_type=definition.generation_type,
            status=status,
            reason=reason,
            inputs=definition.inputs,
            outputs=definition.outputs,
            model_count=model_count,
            models=tuple(models),
            reason_code=reason_code,
        )

    @staticmethod
    def _account_state(account: Any | None) -> dict[str, Any]:
        if account is None:
            return {
                "logged_in": None,
                "token_available": None,
                "services_connected": None,
                "credits": None,
                "credits_loading": False,
            }
        token = getattr(account, "tripo_token", None)
        if token is None:
            # Keep lightweight integrations using the pre-Tripo account shape
            # readable while the real Account uses tripo_token exclusively.
            token = getattr(account, "token", None) or getattr(account, "_token", "")
        return {
            "logged_in": bool(getattr(account, "logged_in", False)),
            "token_available": bool(token),
            "tripo_available": getattr(account, "tripo_available", None),
            "services_connected": getattr(account, "services_connected", None),
            "credits": getattr(account, "credits", None),
            "credits_loading": bool(getattr(account, "credits_loading", False)),
        }


__all__ = [
    "CAPABILITY_DEFINITIONS",
    "CapabilityDefinition",
    "CapabilityRegistry",
    "CapabilitySnapshot",
    "STATUS_AVAILABLE",
    "STATUS_FAILED",
    "STATUS_INITIALIZING",
    "STATUS_NOT_CONFIGURED",
    "STATUS_QUOTA_EXHAUSTED",
    "STATUS_UNAUTHORIZED",
]
