from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .common import GenerationType

if TYPE_CHECKING:
    from ..clients.universal_client import UniversalClient
    from ..clients.wrapper import StudioWrapper
    from ..descriptors.base import WidgetDescriptor
    from ..panels.types import AIStudioPanelType


@dataclass
class StudioSession:
    """Per-area studio selection and descriptor state.

    This first slice keeps the old ``AIStudio.active_*`` access pattern alive
    while moving the state owner out of the panel shell.
    """

    active_panel: AIStudioPanelType
    client_wrapper: StudioWrapper
    active_client: str = ""
    active_category: str = ""
    _last_model_list_ready: bool = False

    _GENERATION_PANEL_VALUES = frozenset(
        generation.value
        for generation in GenerationType
        if generation is not GenerationType.UNKNOWN
    )

    @classmethod
    def _is_generation_panel(cls, panel: Any) -> bool:
        return getattr(panel, "value", panel) in cls._GENERATION_PANEL_VALUES

    def mark_model_list_ready(self, ready: bool) -> None:
        self._last_model_list_ready = ready

    def should_refresh_client(self, model_list_ready: bool) -> bool:
        active_panel_is_generation = self._is_generation_panel(self.active_panel)
        active_panel_value = getattr(self.active_panel, "value", self.active_panel)
        return (
            (
                active_panel_is_generation
                and model_list_ready != self._last_model_list_ready
            )
            or (
                active_panel_is_generation
                and self.active_category != active_panel_value
            )
            or (active_panel_is_generation and not self.active_client)
        )

    def select_panel(self, panel: AIStudioPanelType) -> None:
        self.active_panel = panel

    def select_category(self, category: str) -> None:
        self.active_category = category

    def clear_active_category(self) -> None:
        self.active_category = ""

    def refresh_active_model(
        self,
        category: str,
        available_models: list[str],
        model_list_ready: bool,
    ) -> str | None:
        self.mark_model_list_ready(model_list_ready)
        self.active_category = category

        if not available_models:
            self.clear_active_model()
            return None
        if self.active_client in available_models:
            return None

        model_name = available_models[0]
        self.select_model(model_name)
        return model_name

    def select_model(self, model_name: str) -> None:
        self.active_client = model_name

    def clear_active_model(self) -> None:
        self.active_client = ""

    def ensure_descriptors_loaded(self, client: UniversalClient) -> StudioWrapper:
        self.client_wrapper.ensure_loaded(client)
        return self.client_wrapper

    def get_widgets_by_category(self, category: str) -> list[WidgetDescriptor]:
        return self.client_wrapper.get_widgets_by_category(category)
