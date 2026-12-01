"""Recognition configuration inside the shared settings cards; draw reads snapshots."""
from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ..gui.display_scale import ui_unit
from ..gui.scene_surfaces import scene_button
from ..gui.space_map_controls import map_combo
from ..model_services.ui import ModelPicker

if TYPE_CHECKING:
    import bpy
    from ..panels.settings_panel import SettingsPanel


class RecognitionSettingsUI:
    def __init__(self, panel: SettingsPanel) -> None:
        self.panel, self.app = panel, panel.app
        self._model_picker = ModelPicker("##RecognitionSharedModel")
        self._next_refresh = 0.0
        self._queued = False
        self._models: tuple[tuple[str, str], ...] = (("", "Follow the conversation model"),)
        self._effective = ""
        self._reason = ""

    def refresh(self) -> None:
        if self._queued or monotonic() < self._next_refresh:
            return
        self._queued = True
        def apply(_context: bpy.types.Context) -> None:
            self._queued = False
            self._next_refresh = monotonic() + .5
            queue = self.app.local_references.recognition
            queue.reconcile_settings()
            config = self.app.agent_panel.service.config
            self._models = (("", "Follow the conversation model"),) + tuple(
                (model.key, f"{model.provider} / {model.label}")
                for model in config.list_models() if model.supports_vision)
            status = queue.status(self.app.agent_panel._session_id)
            self._effective, self._reason = status.label, status.reason
        self.app.schedule_action(apply)

    def _set(self, **changes: str | bool) -> None:
        frozen = dict(changes)
        def apply(_context: bpy.types.Context) -> None:
            self.app.local_references.recognition.settings.update(**frozen)
            self._next_refresh = 0.0
            self.app._tag_host_redraw()
        self.app.schedule_action(apply)

    def draw(self) -> None:
        self.refresh()
        panel = self.panel
        settings = self.app.local_references.recognition.settings.read()
        unit = ui_unit(self.app.screen_scale)
        panel._draw_settings_heading("Smart recognition", "Configure the engine used by asset focuses and discovery.")
        config = panel._get_agent_config()
        selected = config.model_service_settings()["overrides"].get("recognition", "")
        def model_control(width: float, height: float) -> None:
            changed, key = self._model_picker.draw(config, selected, width=width, height=height,
                vision=True, session=selected == "@session")
            if changed:
                panel._model_services_ui._set("recognition", key, override=True)
                self._next_refresh = 0.0
        panel._draw_settings_row("focus_engine", "Recognition engine",
            _T("Effective model: {model}").format(model=self._effective or _T("Unavailable")), model_control,
            control_height=40 * unit)
        if self._reason:
            panel._draw_settings_row("focus_engine_status", "Recognition status", _T(self._reason),
                                    lambda _width, _height: None)
        levels = ("none", "auto", "minimal", "low", "medium", "high")
        labels = ("Fast recognition", "Model default", "Minimal reasoning", "Low reasoning", "Medium reasoning", "High reasoning")
        def reasoning_control(width: float, _height: float) -> None:
            changed, index = map_combo("##FocusReasoningSettings", levels.index(settings.reasoning_level),
                                      [_T(label) for label in labels], width=width, unit=unit)
            if changed:
                self._set(reasoning_level=levels[index])
        panel._draw_settings_row("focus_reasoning", "Recognition depth",
                                "Fast recognition avoids unnecessary reasoning for local labels.", reasoning_control,
                                control_height=40 * unit)
        def insert_control(width: float, height: float) -> None:
            if scene_button("##RecognitionAutoInsert", _T("On") if settings.auto_insert else _T("Off"),
                            size=(width, height), unit=unit, selected=settings.auto_insert):
                self._set(auto_insert=not settings.auto_insert)
        panel._draw_settings_row("focus_auto_insert", "Add recognition results to the chat",
            "Parts from local recognition sampling and automatic discovery join the current chat draft. When off, "
            "they are only marked on the object; click a marker or use the discovery panel to add them. Applies to "
            "every Blender file.",
            insert_control, control_height=40 * unit)
        panel._draw_action_row("focus_manage_models", "Custom recognition models",
            "Choose a shared visual model in Models & Services. Missing selections never switch providers automatically.",
            "Models & Services", lambda: panel.open_unified("generation"))
        running = self.app.focus_discovery.background_active()
        panel._draw_action_row("focus_background_run", "Discover while idle",
            "Discovers the selected object again 1.5 seconds after it changes, at most 5 times within 5 minutes; "
            "may incur charges. The discovery panel asks before it starts.",
            "Stop" if running else "Set up…",
            self._stop_background if running else self._background_run)

    def _stop_background(self) -> None:
        self.app.schedule_action(lambda _context: self.app.focus_discovery.stop())

    def _background_run(self) -> None:
        self.app.focus_discovery.confirm_background()
        if self.panel.unified_open:
            self.panel.toggle_unified()
            imgui.close_current_popup()
