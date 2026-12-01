"""Per-model Genesis defaults, separate from shared text and vision routing."""
from __future__ import annotations

from typing import TYPE_CHECKING

import bpy

from ....i18n import _T
from ....logger import logger
from ...gui.controls import Dropdown, dropdown_style
from ...model_services.ui import ModelPicker
from .model_reasoning_control import reasoning_label

if TYPE_CHECKING:
    from ...panels.settings_panel import SettingsPanel


class GenesisReasoningDefaultsSettings:
    def __init__(self, panel: SettingsPanel) -> None:
        self.panel = panel
        self.model_key = ""
        self.model_picker = ModelPicker("##GenesisReasoningDefaultsModel")
        self.level_dropdown = Dropdown(dropdown_style(), "##GenesisReasoningDefaultLevel")

    def _set_level(self, model_key: str, level: str) -> None:
        # Freeze the chosen model before deferring the write outside drawing.
        def apply(_context: bpy.types.Context) -> None:
            try:
                config = self.panel._get_agent_config()
                config.set_genesis_reasoning_default(model_key, level)
                self.panel._reload_agent_config_snapshot()
            except (ValueError, OSError):
                logger.exception("Cannot save Genesis reasoning default")
                self.panel.app.push_error_message(
                    _T("Could not save the default reasoning level. Please try again."))

        self.panel.app.schedule_action(apply)

    def draw(self) -> None:
        panel = self.panel
        config = panel._get_agent_config()
        panel._draw_settings_heading(
            "Agent Mode reasoning defaults",
            "Remember a default level for each model. Conversations can override it.",
        )

        def choose_model(width: float, height: float) -> None:
            changed, value = self.model_picker.draw(
                config, self.model_key, width=width, height=height)
            if changed:
                self.model_key = value

        panel._draw_settings_row(
            "genesis_reasoning_model", "Conversation model",
            "Choose the model whose Agent Mode reasoning default you want to edit.",
            choose_model, control_width=300.0,
        )
        model = config.resolve_model(self.model_key or config.default_model_key)
        if model is None or not model.reasoning_levels:
            panel._draw_readonly_row(
                "genesis_reasoning_default", "Default reasoning level",
                "Only levels supported by the selected model are available.",
                _T("Select an available conversation model.") if model is None
                else _T("This model has no adjustable reasoning level."),
            )
            return
        selected = config.genesis_reasoning_default(model.key)

        def choose_level(width: float, height: float) -> None:
            items = [(value, reasoning_label(value)) for value in ("auto", *model.reasoning_levels)]
            changed, value = self.level_dropdown.style(dropdown_style()).size(width, height).render(
                reasoning_label(selected), items, selected)
            if changed:
                self._set_level(model.key, str(value))

        panel._draw_settings_row(
            "genesis_reasoning_default", "Default reasoning level",
            "Used when a conversation has no override. Running turns keep their current level.",
            choose_level, control_width=236.0,
        )
