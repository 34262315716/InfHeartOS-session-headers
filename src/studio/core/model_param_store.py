from collections.abc import Callable
from copy import deepcopy
from typing import Any


class ModelParamStore:
    def __init__(self, default_factory: Callable[[], dict[str, Any]]):
        self._params: dict[str, dict[str, Any]] = {}
        self._default_factory = default_factory

    def ensure(self, model_name: str) -> None:
        if model_name not in self._params:
            self._params[model_name] = self._default_factory()

    def params_for(self, model_name: str) -> dict[str, Any]:
        self.ensure(model_name)
        return self._params[model_name]

    def get_value(self, model_name: str, prop: str) -> Any:
        return self.params_for(model_name).get(prop, None)

    def set_value(self, model_name: str, prop: str, value: Any) -> bool:
        params = self.params_for(model_name)
        changed = params.get(prop) != value
        params[prop] = value
        return changed

    def snapshot(self, model_name: str) -> dict[str, Any]:
        """Return a detached copy suitable for persistence or model transfer."""
        return deepcopy(self.params_for(model_name))

    def restore(self, model_name: str, params: dict[str, Any]) -> None:
        """Restore saved values and backfill parameters added since they were saved."""
        defaults = self._default_factory()
        restored = deepcopy(params)
        for prop, default in defaults.items():
            if prop not in restored or (restored[prop] is None and default is not None):
                restored[prop] = deepcopy(default)
        self._params[model_name] = restored

    def model_names(self) -> tuple[str, ...]:
        return tuple(self._params)
