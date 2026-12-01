from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from ..core.model_param_store import ModelParamStore


GetCurrentModel = Callable[[], str]
SetCurrentModel = Callable[[str], None]
MarkDirty = Callable[[], None]


def current_model_params(current_model_name: str, model_params: ModelParamStore) -> dict[str, Any]:
    return dict(model_params.params_for(current_model_name))


def get_model_value(current_model_name: str, model_params: ModelParamStore, prop: str) -> Any:
    return model_params.get_value(current_model_name, prop)


def set_model_value(
    current_model_name: str,
    model_params: ModelParamStore,
    prop: str,
    value: Any,
    mark_dirty: MarkDirty,
) -> bool:
    changed = model_params.set_value(current_model_name, prop, value)
    if changed:
        mark_dirty()
    return changed


@contextmanager
def temporary_current_model(
    get_current_model: GetCurrentModel,
    set_current_model: SetCurrentModel,
    model_name: str,
):
    old_model_name = get_current_model()
    try:
        set_current_model(model_name)
        yield old_model_name
    finally:
        set_current_model(old_model_name)
