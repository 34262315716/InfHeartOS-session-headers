"""One settings owner for text/vision routing; generation retains its protocols."""
from __future__ import annotations

from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ...utils import get_pref
from .migration import retry_model_service_migration
from ..agent.config import OFFICIAL_PROVIDER_NAME
from ..agent.official_provider import OfficialProvider
from ..gui.controls import Dropdown, dropdown_style
from ..gui.widgets import CustomWidgets
from .ui import ModelPicker, effective_label
from .requests import OFFICIAL_BILLING_SOURCE, usage_records

if TYPE_CHECKING:
    from ..agent.config import AgentConfig, ModelOption
    from ..panels.settings_panel import SettingsPanel


class ModelServicesSettings:
    def __init__(self, panel: SettingsPanel) -> None:
        self.panel = panel
        self._pickers: dict[str, ModelPicker] = {}
        self._protocol = Dropdown(dropdown_style(), "##OfficialProtocol")
        self._show_official_models = False
        self._official_catalog_source: list[ModelOption] | None = None
        self._official_catalog: list[ModelOption] = []

    def _official_models(self, config: AgentConfig) -> list[ModelOption]:
        catalog = config.list_all_models()
        if catalog is not self._official_catalog_source:
            self._official_catalog_source = catalog
            self._official_catalog = [model for model in catalog if model.provider == OFFICIAL_PROVIDER_NAME]
        return self._official_catalog

    def _official_status(self, config: AgentConfig) -> str:
        if not OfficialProvider.get_instance().logged_in():
            return _T("Sign in to use official models")
        models = self._official_models(config)
        if not models:
            return _T("No official models in the catalog")
        enabled = sum(config.model_enabled(model.key) for model in models)
        if not enabled:
            return _T("All official models are disabled")
        return _T("{enabled} of {total} official models enabled").format(enabled=enabled, total=len(models))

    def _toggle_official_models(self) -> None:
        self._show_official_models = not self._show_official_models

    def _set_official_model_enabled(self, model_key: str, enabled: bool) -> None:
        def apply(_context: bpy.types.Context) -> None:
            config = self.panel._get_agent_config()
            try:
                config.set_model_enabled(model_key, enabled)
                self.panel._reload_agent_config_snapshot()
            except (ValueError, OSError) as exc:
                self.panel.app.push_error_message(_T("Could not save the official model setting: {error}").format(error=_T(str(exc))))
        self.panel.app.schedule_action(apply)

    def _draw_official_model_row(self, config: AgentConfig, model: ModelOption) -> None:
        def control(width: float, height: float) -> None:
            changed, enabled = CustomWidgets.bool_toggle("##value", config.model_enabled(model.key))
            if changed:
                self._set_official_model_enabled(model.key, enabled)
        self.panel._draw_settings_row("official_model_" + model.key, model.label, model.model_id,
                                      control, control_width=54.0)

    def _set(self, name: str, value: str, *, override: bool = False) -> None:
        def apply(_context: bpy.types.Context) -> None:
            config = self.panel._get_agent_config()
            try:
                if override:
                    values = dict(config.model_service_settings()["overrides"])
                    values[name] = value
                    config.set_model_service_settings(overrides=values)
                elif name == "official_api_mode":
                    config.set_official_api_mode(value)
                else:
                    config.set_model_service_settings(**{name: value})
                self.panel._reload_agent_config_snapshot()
            except (ValueError, OSError) as exc:
                self.panel.app.push_error_message(_T(str(exc)))
        self.panel.app.schedule_action(apply)

    def _draw_model_row(self, key: str, label: str, description: str, *, vision: bool = False,
                        override: bool = False) -> None:
        config = self.panel._get_agent_config()
        settings = config.model_service_settings()
        selected = settings["overrides"].get(key, "") if override else settings[key]
        if key not in self._pickers:
            self._pickers[key] = ModelPicker("##SharedModel_" + key)
        picker = self._pickers[key]
        def control(width: float, height: float) -> None:
            changed, value = picker.draw(config, selected, width=width, height=height,
                vision=vision, image_output=key == "background_removal",
                inherit=override, session=selected == "@session",
                inherit_label="Follow the default for each input type" if key == "scene_analysis" else "")
            if changed:
                self._set(key, value, override=override)
        self.panel._draw_settings_row(key, label, description, control, control_width=300)
        if override:
            session = self.panel.app.agent_panel.current_session()
            self.panel._draw_readonly_row(key + "_effective", "Effective model",
                "The selected service handles this request; no automatic provider fallback.",
                effective_label(config, key, has_images=vision,
                    session_model_key=session.model_key if session else ""))

    def _retry_migration(self, *, use_shared_defaults: bool = False) -> None:
        def apply(_context: bpy.types.Context) -> None:
            pref = get_pref()
            config = self.panel._get_agent_config()
            if retry_model_service_migration(config, pref.prompt_optimizer_base_url,
                pref.prompt_optimizer_api_key, pref.prompt_optimizer_model_id,
                use_shared_defaults=use_shared_defaults):
                self.panel._reload_agent_config_snapshot()
            else:
                self.panel.app.push_error_message(config.migration_error)
        self.panel.app.schedule_action(apply)

    def _confirm_shared_reverse(self) -> None:
        def apply(_context: bpy.types.Context) -> None:
            config = self.panel._get_agent_config()
            try:
                config.set_model_service_settings(reverse_legacy_pending=False)
                self.panel._reload_agent_config_snapshot()
            except (ValueError, OSError) as exc:
                self.panel.app.push_error_message(_T(str(exc)))
        self.panel.app.schedule_action(apply)

    def draw(self) -> None:
        panel = self.panel
        config = panel._get_agent_config()
        settings = config.model_service_settings()
        panel._draw_settings_heading("Models & Services", "One provider directory for Agent Mode and creative assistance.")
        if config.load_error or config.migration_error or config.model_service_error:
            imgui.text_wrapped(config.migration_error or config.model_service_error or _T("agent_config.json is invalid"))
            panel._draw_action_row("retry_model_migration", "Retry settings migration",
                "Retry after repairing the saved configuration. Original settings remain preserved.",
                "Retry migration", self._retry_migration)
            if not config.load_error and not config.model_service_error:
                panel._draw_action_row("skip_legacy_models", "Use shared defaults instead",
                    "Explicitly stop importing failed legacy selections and use the defaults chosen above. Original settings remain preserved.",
                    "Use shared defaults", lambda: self._retry_migration(use_shared_defaults=True))
        panel._draw_action_row("manage_models", "Service providers",
            "Configure URLs, API keys and model capabilities once for all text and vision tools.",
            "Manage providers", panel.request_model_providers)
        self._draw_model_row("text_model", "Default text model", "Used by new conversations, prompt optimization and training assistance.")
        self._draw_model_row("vision_model", "Default vision model", "Used by recognition, OCR, image analysis and visual image tools.", vision=True)
        panel._draw_readonly_row("official_models", "Official service", "Uses your logged-in account and bills Genesis CP.",
                                self._official_status(config))
        panel._draw_action_row("official_model_management", "Official models",
            "Choose which official models appear in model pickers. Disabling a model keeps saved defaults.",
            "Hide models" if self._show_official_models else "Manage models", self._toggle_official_models)
        if self._show_official_models:
            models = self._official_models(config)
            if not models:
                imgui.text_disabled(_T("No official models in the catalog"))
            for model in models:
                self._draw_official_model_row(config, model)
        def protocol_control(width: float, height: float) -> None:
            items = [("responses", "Responses"), ("chat_completions", "Chat Completions")]
            changed, mode = self._protocol.style(dropdown_style()).size(width, height).render(
                dict(items)[config.official_api_mode], items, config.official_api_mode)
            if changed:
                self._set("official_api_mode", str(mode))
        panel._draw_settings_row("official_protocol", "Official protocol", "Responses is recommended for the official service.", protocol_control)
        panel._draw_action_row("refresh_official_models", "Official model catalog", "Refresh available models after logging in.",
            "Refresh models", lambda: bpy.ops.bas.refresh_official_agent_models())
        if panel._draw_collapsible_settings_section("model_purposes", "Advanced model choices", "Leave each tool on its default, or explicitly choose a different model."):
            self._draw_model_row("optimizer", "Prompt optimizer", "Refine a prompt without starting a conversation.", override=True)
            self._draw_model_row("recognition", "Recognition and discovery", "Uses the same visual model for asset focuses and bounded discovery.", vision=True, override=True)
            self._draw_model_row("ocr", "Text in images (OCR)", "Reads text from an image using the default vision model.", vision=True, override=True)
            self._draw_model_row("scene_analysis", "Scene analysis", "Text uses the text default; image input requires a visual model.", override=True)
            self._draw_model_row("training", "Training assistance", "Plans and explanations remain subject to training permissions.", override=True)
            self._draw_model_row("prompt_reverse", "Image to Prompt", "Uses the shared vision model and its provider billing.", vision=True, override=True)
            def matting_route(width: float, height: float) -> None:
                imgui.text_disabled("GPT-Image-2.5-Sunburst · 2K")
            panel._draw_settings_row("background_removal", "Background removal",
                "Uses Sunburst image generation and a local grayscale matte. Legacy Responses choices are preserved but unused.",
                matting_route)
        if settings["reverse_legacy_pending"]:
            panel._draw_action_row("reverse_legacy_pending", "Legacy image-to-prompt service",
                "The legacy image-to-prompt service with fixed credit pricing will not switch services automatically. Before using image-to-prompt, confirm that billing will use the shared vision model.",
                "Use shared vision model", self._confirm_shared_reverse)
        if panel._draw_collapsible_settings_section("model_usage", "Recent model requests", "Local session records show reported usage; missing usage or price stays unknown."):
            records = usage_records()
            if not records:
                imgui.text_disabled(_T("No requests in this session"))
            for record in reversed(records[-8:]):
                tokens = str(record.total_tokens) if record.total_tokens is not None else _T("Unknown")
                imgui.text_wrapped(f"{_T(record.purpose)} · {record.model_key} · {_T(record.status)} · {tokens} tokens")
                imgui.text_disabled(_T("Genesis CP" if record.billing_source == OFFICIAL_BILLING_SOURCE else "Your API provider"))
