from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ...account.task_auth import TaskAuth
    from ...config.model_registry import ModelConfig


@dataclass(frozen=True)
class ProviderValidationContext:
    """Provider validation context shared by model validators."""

    task_id: str
    auth: "TaskAuth"
    model_config: "ModelConfig"
    params: dict[str, Any]


class ModelValidator(ABC):
    """Base class for model-specific provider validators."""

    def validate_before_submit(self, context: ProviderValidationContext) -> None:
        """Check local inputs before task creation, without rendering or uploading."""
        return

    @abstractmethod
    def validate(self, context: ProviderValidationContext) -> None:
        """Validate final provider params before request building.

        Validators should raise an exception with a user-facing message when
        the params are invalid.
        """
        pass
