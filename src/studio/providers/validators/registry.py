from __future__ import annotations

from typing import Callable

from bpy.app.translations import pgettext as _T

from .base import ModelValidator

from ....logger import logger


ValidatorFactory = type[ModelValidator] | Callable[[], ModelValidator]


class ModelValidatorRegistry:
    """Registry for model-specific provider validators."""

    _validators: dict[str, ValidatorFactory] = {}
    _instances: dict[str, ModelValidator] = {}

    @classmethod
    def register(cls, name: str, validator_class: ValidatorFactory) -> None:
        """Register a validator class or factory by config name."""
        if not (callable(validator_class) or (isinstance(validator_class, type) and issubclass(validator_class, ModelValidator))):
            raise TypeError(f"{validator_class} must be a subclass of ModelValidator or a callable factory")

        cls._validators[name] = validator_class
        logger.info(f"Registered model validator: {name}")

    @classmethod
    def get(cls, name: str) -> ModelValidator:
        """Get a singleton validator instance by name."""
        if name not in cls._validators:
            raise ValueError(_T("Model validator '{name}' not registered.").format(name=name))

        if name not in cls._instances:
            cls._instances[name] = cls._validators[name]()

        return cls._instances[name]

    @classmethod
    def list_validators(cls) -> list[str]:
        """List all registered validator names."""
        return list(cls._validators.keys())

    @classmethod
    def has_validator(cls, name: str) -> bool:
        """Check whether a validator is registered."""
        return name in cls._validators
