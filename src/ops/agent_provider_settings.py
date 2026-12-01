"""Operators for editing Agent providers and models from add-on preferences."""

from __future__ import annotations

import threading
import textwrap
import time
from dataclasses import dataclass, field
from uuid import uuid4

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import OPS_TCTX, _T, PROP_TCTX
from ..studio.agent.config import (
    OFFICIAL_PROVIDER_NAME,
    AgentConfig,
    ModelOption,
    infer_supports_vision,
    infer_token_capability,
    list_reasoning_presets,
    resolve_reasoning_capability,
)
from ..studio.agent.official_provider import OfficialProvider
from ..studio.agent.provider_discovery import fetch_openai_models
from ..studio.agent.runtime.service import AgentService
from ..studio.model_services.config import get_shared_config
from ..studio.model_services.requests import ModelRequestError, request_text
from ..utils.ime_event import is_ime_event
from ..utils.blender_dialogs import track_dialog


def _op(msgid: str) -> str:
    return iface(msgid, msgctxt=OPS_TCTX)


def _ui_icon(name: str) -> str:
    from ..preferences import ui_icon

    return ui_icon(name)


def _reload_running_agent() -> None:
    AgentService.reload_model_config_if_created()


_PROVIDER_API_MODE_ITEMS = (
    ("AUTO", "Automatic", "Choose the API mode on each model"),
    ("CHAT_COMPLETIONS", "Chat Completions", "Use /chat/completions by default"),
    ("RESPONSES", "Responses", "Use /responses by default"),
)

_MODEL_API_MODE_ITEMS = (
    ("INHERIT", "Inherit Provider", "Use the provider default or automatic detection"),
    ("CHAT_COMPLETIONS", "Chat Completions", "Use /chat/completions"),
    ("RESPONSES", "Responses", "Use /responses"),
)

# 官方渠道没有 inherit/auto: Responses 是被验证的默认路径, Chat 只是兼容回退。
_OFFICIAL_API_MODE_ITEMS = (
    ("RESPONSES", "Responses", "Use /responses (recommended)"),
    ("CHAT_COMPLETIONS", "Chat Completions", "Use /chat/completions (compatibility only)"),
)

_REASONING_PRESET_ITEMS = (
    (
        "AUTO",
        "Automatic (Model ID)",
        "Detect supported reasoning levels from the exact model ID",
    ),
    *(
        (
            capability.key.upper(),
            capability.label,
            (
                ", ".join(capability.levels)
                if capability.levels
                else "Do not show or send reasoning controls for this model"
            ),
        )
        for capability in list_reasoning_presets()
    ),
)


_REASONING_PRESET_STORAGE = {
    identifier: identifier.lower()
    for identifier, _label, _description in _REASONING_PRESET_ITEMS
}


def _mode_for_storage(value: str) -> str:
    values = {
        "AUTO": "",
        "INHERIT": "",
        "CHAT_COMPLETIONS": "chat_completions",
        "RESPONSES": "responses",
    }
    return values.get(str(value), "")


def _mode_for_operator(value: str, *, provider: bool) -> str:
    mode = str(value or "").strip().lower()
    if mode == "responses":
        return "RESPONSES"
    if mode in {"chat", "chat_completion", "chat_completions"}:
        return "CHAT_COMPLETIONS"
    return "AUTO" if provider else "INHERIT"


# Generation limits beyond this are typing mistakes: no model writes 10 million tokens at once.
_MAX_OUTPUT_LIMIT = 10_000_000
_JsonValue = str | int | float | bool | None | list["_JsonValue"] | dict[str, "_JsonValue"]


def _token_count(value: _JsonValue) -> int:
    """A saved positive token count; anything else (absent, boolean, text) is 0."""
    return value if type(value) is int and 0 < value <= _MAX_OUTPUT_LIMIT else 0


def _reasoning_preset_for_operator(value: object) -> str:
    preset = str(value or "auto").strip().upper()
    return preset if preset in _REASONING_PRESET_STORAGE else "AUTO"


class EditAgentProvider(bpy.types.Operator):
    bl_idname = "bas.edit_agent_provider"
    bl_label = "Configure Agent Provider"
    bl_description = "Add or edit an OpenAI-compatible Agent provider"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    original_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    provider_name: bpy.props.StringProperty(
        name="Provider Name",
        description="Stable name used in model keys, for example openai or local",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    base_url: bpy.props.StringProperty(
        name="Base URL",
        description="API base including /v1 when required, for example https://api.openai.com/v1",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    api_key: bpy.props.StringProperty(
        name="API Key",
        subtype="PASSWORD",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    api_mode: bpy.props.EnumProperty(
        name="Default API Mode",
        items=_PROVIDER_API_MODE_ITEMS,
        default="AUTO",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if self.original_name:
            provider = AgentConfig().get_provider_config(self.original_name)
            if provider is None:
                self.report({"ERROR"}, _op("Provider not found"))
                return {"CANCELLED"}
            self.provider_name = self.original_name
            self.base_url = str(provider.get("base_url", ""))
            self.api_key = str(provider.get("api_key", ""))
            self.api_mode = _mode_for_operator(
                str(provider.get("api_mode", "")),
                provider=True,
            )
        else:
            self.provider_name = ""
            self.base_url = ""
            self.api_key = ""
            self.api_mode = "AUTO"
        return track_dialog(self, context.window_manager.invoke_props_dialog(self, width=520))

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        name_row = layout.row()
        name_row.enabled = not bool(self.original_name)
        name_row.prop(self, "provider_name")
        layout.prop(self, "base_url")
        layout.prop(self, "api_key")
        layout.prop(self, "api_mode")
        layout.label(
            text=_op("The API key is stored locally in agent_config.json."),
            icon=_ui_icon("INFO"),
        )

    def execute(self, _context: bpy.types.Context) -> set[str]:
        config = AgentConfig()
        if (
            not self.original_name
            and config.get_provider_config(self.provider_name) is not None
        ):
            self.report({"ERROR"}, _op("A provider with this name already exists"))
            return {"CANCELLED"}
        try:
            config.upsert_provider(
                self.provider_name,
                base_url=self.base_url,
                api_key=self.api_key,
                api_mode=_mode_for_storage(self.api_mode),
                original_name=self.original_name,
            )
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, _op("Agent provider saved"))
        return {"FINISHED"}


class RemoveAgentProvider(bpy.types.Operator):
    bl_idname = "bas.remove_agent_provider"
    bl_label = "Remove Agent Provider"
    bl_description = "Remove this provider and all of its configured models"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        return track_dialog(self, context.window_manager.invoke_confirm(self, _event))

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            AgentConfig().remove_provider(self.provider_name)
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, _op("Agent provider removed"))
        return {"FINISHED"}


class EditAgentModel(bpy.types.Operator):
    bl_idname = "bas.edit_agent_model"
    bl_label = "Configure Agent Model"
    bl_description = "Add or edit a model exposed by this provider"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    original_model_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    model_id: bpy.props.StringProperty(
        name="Model ID",
        description="Exact model identifier sent to the provider",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    display_name: bpy.props.StringProperty(
        name="Display Name",
        description="Friendly name shown in the Agent model selector",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    supports_vision: bpy.props.BoolProperty(
        name="Supports Vision",
        description="Allow this model to receive image attachments",
        default=False,
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    supports_image_output: bpy.props.BoolProperty(
        name="Supports Image Output",
        description="Allow image generation through the Responses protocol; enable only when confirmed by the provider",
        default=False,
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    api_mode: bpy.props.EnumProperty(
        name="API Mode",
        items=_MODEL_API_MODE_ITEMS,
        default="INHERIT",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    reasoning_preset: bpy.props.EnumProperty(
        name="Reasoning Support",
        description="Automatically detect the model capability or choose a validated preset",
        items=_REASONING_PRESET_ITEMS,
        default="AUTO",
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    max_output_tokens: bpy.props.IntProperty(
        name="Output Limit",
        description="Most tokens one reply may use, thinking included; 0 is automatic",
        default=0,
        min=0,
        max=_MAX_OUTPUT_LIMIT,
        translation_context=OPS_TCTX,
        options={"SKIP_SAVE"},
    )
    # The provider-wide limit a model without its own limit inherits; 0 when none.
    provider_output_tokens: bpy.props.IntProperty(options={"HIDDEN", "SKIP_SAVE"})
    # Opened from a truncated reply: the Output Limit field takes the keyboard at once.
    focus_output_limit: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        provider = AgentConfig().get_provider_config(self.provider_name)
        self.provider_output_tokens = _token_count(provider.get("max_output_tokens")) if provider else 0
        if self.original_model_id:
            if provider is None:
                self.report({"ERROR"}, _op("Provider not found"))
                return {"CANCELLED"}
            model = next(
                (
                    item
                    for item in provider.get("models", ())
                    if isinstance(item, dict)
                    and str(item.get("id", "")).strip() == self.original_model_id
                ),
                None,
            )
            if model is None:
                self.report({"ERROR"}, _op("Model not found"))
                return {"CANCELLED"}
            self.model_id = self.original_model_id
            self.display_name = str(model.get("label") or self.original_model_id)
            self.supports_vision = bool(
                model.get(
                    "supports_vision",
                    infer_supports_vision(self.original_model_id),
                )
            )
            self.supports_image_output = model.get("supports_image_output") is True
            self.api_mode = _mode_for_operator(
                str(model.get("api_mode", "")),
                provider=False,
            )
            self.reasoning_preset = _reasoning_preset_for_operator(
                model.get("reasoning_preset", "auto")
            )
            self.max_output_tokens = _token_count(model.get("max_output_tokens"))
        else:
            self.model_id = ""
            self.display_name = ""
            self.supports_vision = False
            self.supports_image_output = False
            self.api_mode = "INHERIT"
            self.reasoning_preset = "AUTO"
            self.max_output_tokens = 0
        return track_dialog(self, context.window_manager.invoke_props_dialog(self, width=520))

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        layout.label(text=self.provider_name, icon=_ui_icon("NETWORK_DRIVE"))
        id_row = layout.row()
        id_row.enabled = not bool(self.original_model_id)
        id_row.prop(self, "model_id")
        layout.prop(self, "display_name")
        layout.prop(self, "supports_vision")
        layout.prop(self, "supports_image_output")
        layout.prop(self, "api_mode")
        layout.prop(self, "reasoning_preset")
        preset = _REASONING_PRESET_STORAGE.get(self.reasoning_preset, "auto")
        capability = resolve_reasoning_capability(self.model_id, preset)
        if capability.levels:
            layout.label(
                text=_op("Available reasoning levels: {levels}").format(
                    levels=", ".join(("auto", *capability.levels))
                ),
                icon=_ui_icon("INFO"),
            )
        else:
            layout.label(
                text=_op("No reasoning controls detected for this model"),
                icon=_ui_icon("INFO"),
            )
        limit_row = layout.row()
        limit_row.activate_init = self.focus_output_limit
        limit_row.prop(self, "max_output_tokens")
        if not self.max_output_tokens:
            automatic = self.provider_output_tokens or infer_token_capability(self.model_id).max_output_tokens
            layout.label(
                text=(_op("Automatic: {tokens}").format(tokens=automatic) if automatic
                      else _op("Automatic: service default")),
                icon=_ui_icon("INFO"),
            )

    def execute(self, _context: bpy.types.Context) -> set[str]:
        if not self.original_model_id:
            provider = AgentConfig().get_provider_config(self.provider_name)
            if provider is not None and any(
                isinstance(item, dict)
                and str(item.get("id", "")).strip() == self.model_id.strip()
                for item in provider.get("models", ())
            ):
                self.report({"ERROR"}, _op("A model with this ID already exists"))
                return {"CANCELLED"}
        try:
            AgentConfig().upsert_model(
                self.provider_name,
                self.model_id,
                label=self.display_name,
                supports_vision=self.supports_vision,
                supports_image_output=self.supports_image_output,
                api_mode=_mode_for_storage(self.api_mode),
                reasoning_preset=_REASONING_PRESET_STORAGE.get(
                    self.reasoning_preset,
                    "auto",
                ),
                max_output_tokens=self.max_output_tokens,
                original_model_id=self.original_model_id,
            )
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, _op("Agent model saved"))
        return {"FINISHED"}


class SetDefaultAgentModel(bpy.types.Operator):
    bl_idname = "bas.set_default_agent_model"
    bl_label = "Set Default Agent Model"
    bl_description = "Use this model as the default for new Agent sessions"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    model_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            AgentConfig().set_default_model(self.provider_name, self.model_id)
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, _op("Default Agent model updated"))
        return {"FINISHED"}


class ToggleAgentModelEnabled(bpy.types.Operator):
    bl_idname = "bas.toggle_agent_model_enabled"
    bl_label = "Enable Agent Model"
    bl_description = "Show or hide this model across Agent-powered features"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    model_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    enabled: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            AgentConfig().set_model_enabled(
                f"{self.provider_name}/{self.model_id}",
                self.enabled,
            )
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class ToggleOfficialAgentModels(bpy.types.Operator):
    bl_idname = "bas.toggle_official_agent_models"
    bl_label = "Toggle Official Agent Models"
    bl_description = "Show or hide the Genesis CP-billed official models in the Agent"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    enabled: bpy.props.BoolProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            AgentConfig().set_official_enabled(self.enabled)
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class ConfirmSharedPromptReverse(bpy.types.Operator):
    bl_idname = "bas.confirm_shared_prompt_reverse"
    bl_label = "Use Shared Vision Model"
    bl_description = (
        "Retire the old fixed-credit prompt-reverse route and use the selected "
        "shared vision model with its provider billing"
    )
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            get_shared_config().set_model_service_settings(reverse_legacy_pending=False)
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, _T("Image-to-prompt now uses the shared vision model"))
        return {"FINISHED"}


class SetOfficialAgentApiMode(bpy.types.Operator):
    bl_idname = "bas.set_official_agent_api_mode"
    bl_label = "Set Official Agent API Mode"
    bl_description = (
        "Choose the OpenAI-compatible API used by the official models; "
        "Responses is the validated default"
    )
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    api_mode: bpy.props.EnumProperty(
        name="API Mode",
        items=_PROVIDER_API_MODE_ITEMS,
        default="RESPONSES",
        options={"HIDDEN", "SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            config = AgentConfig()
            mode = _mode_for_storage(self.api_mode)
            if self.provider_name == OFFICIAL_PROVIDER_NAME:
                config.set_official_api_mode(mode)
            else:
                config.set_provider_api_mode(self.provider_name, mode)
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class RefreshOfficialAgentModels(bpy.types.Operator):
    bl_idname = "bas.refresh_official_agent_models"
    bl_label = "Refresh Official Agent Models"
    bl_description = "Fetch the official model list again using the current sign-in"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    def execute(self, _context: bpy.types.Context) -> set[str]:
        official = OfficialProvider.get_instance()
        if not official.logged_in():
            self.report({"WARNING"}, _op("Sign in to fetch official models"))
            return {"CANCELLED"}
        if not official.refresh_async():
            self.report({"INFO"}, _op("Official model refresh is already running"))
            return {"CANCELLED"}
        return {"FINISHED"}


class RemoveAgentModel(bpy.types.Operator):
    bl_idname = "bas.remove_agent_model"
    bl_label = "Remove Agent Model"
    bl_description = "Remove this model from the Agent model selector"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    model_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        return track_dialog(self, context.window_manager.invoke_confirm(self, _event))

    def execute(self, _context: bpy.types.Context) -> set[str]:
        try:
            AgentConfig().remove_model(self.provider_name, self.model_id)
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, _op("Agent model removed"))
        return {"FINISHED"}


@dataclass
class _DiscoveryJob:
    done: threading.Event = field(default_factory=threading.Event)
    models: list[dict] = field(default_factory=list)
    error: str = ""


class DiscoverAgentModels(bpy.types.Operator):
    bl_idname = "bas.discover_agent_models"
    bl_label = "Fetch OpenAI Models"
    bl_description = (
        "Fetch models from the provider's OpenAI-compatible /models endpoint"
    )
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    replace_models: bpy.props.BoolProperty(
        name="Sync Models",
        description="Replace all models for this provider with the latest API models",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    _timer = None
    _job: _DiscoveryJob | None = None
    _cursor_set = False

    @classmethod
    def description(cls, _context, properties):
        if properties.replace_models:
            return _op("Replace all models for this provider with the latest API models")
        return cls.bl_description

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        provider = AgentConfig().get_provider_config(self.provider_name)
        if provider is None:
            self.report({"ERROR"}, _op("Provider not found"))
            return {"CANCELLED"}

        job = _DiscoveryJob()
        self._job = job
        base_url = str(provider.get("base_url", ""))
        api_key = str(provider.get("api_key", ""))

        def worker() -> None:
            try:
                job.models = fetch_openai_models(base_url, api_key)
            except Exception as exc:
                job.error = str(exc)
            finally:
                job.done.set()

        threading.Thread(
            target=worker,
            name="AgentModelDiscovery",
            daemon=True,
        ).start()
        self._timer = context.window_manager.event_timer_add(
            0.2,
            window=context.window,
        )
        context.window_manager.modal_handler_add(self)
        if context.window is not None:
            context.window.cursor_modal_set("WAIT")
            self._cursor_set = True
        self.report({"INFO"}, _op("Fetching models from provider…"))
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        if event.type == "ESC":
            self._finish_modal(context)
            return {"CANCELLED"}
        if event.type != "TIMER" or self._job is None or not self._job.done.is_set():
            return {"PASS_THROUGH"}

        job = self._job
        self._finish_modal(context)
        if job.error:
            self.report({"ERROR"}, job.error)
            return {"CANCELLED"}
        try:
            added, existing = AgentConfig().add_discovered_models(
                self.provider_name,
                [model["id"] for model in job.models],
                replace=self.replace_models,
                model_metadata=job.models,
            )
            _reload_running_agent()
        except (OSError, ValueError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if self.replace_models:
            self.report(
                {"INFO"},
                _op("Model sync complete: {count} models").format(count=added),
            )
            return {"FINISHED"}
        self.report(
            {"INFO"},
            _op(
                "Model discovery complete: {added} added, {existing} already configured"
            ).format(
                added=added,
                existing=existing,
            ),
        )
        return {"FINISHED"}

    def cancel(self, context: bpy.types.Context) -> None:
        self._finish_modal(context)

    def _finish_modal(self, context: bpy.types.Context) -> None:
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if self._cursor_set and context.window is not None:
            context.window.cursor_modal_restore()
            self._cursor_set = False


@dataclass
class _ConnectionTest:
    models: tuple[ModelOption, ...]
    items: tuple[tuple[str, str, str, int], ...]
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    running: bool = False
    reply: str = ""
    error: str = ""
    model_label: str = ""
    region: bpy.types.Region | None = None
    started_at: float | None = None
    finished_at: float | None = None

    @property
    def elapsed_seconds(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.monotonic()
        return max(0.0, end - self.started_at)


_CONNECTION_TESTS: dict[str, _ConnectionTest] = {}


def cancel_connection_tests() -> None:
    for job in _CONNECTION_TESTS.values():
        job.cancel.set()
    _CONNECTION_TESTS.clear()


def _test_model_items(
    operator: TestAgentProviderConnection, _context: bpy.types.Context,
) -> tuple[tuple[str, str, str, int], ...]:
    job = _CONNECTION_TESTS.get(operator.test_id)
    return job.items if job is not None else ()


def _run_connection_test(job: _ConnectionTest, model: ModelOption) -> None:
    if job.started_at is None:
        job.started_at = time.monotonic()
    try:
        job.reply = request_text(
            model=model, messages=[{"role": "user", "content": "hi"}],
            purpose="connection_test", cancel=job.cancel,
            deadline=60, read_timeout=45, max_chars=4000,
        )
    except InterruptedError:
        pass
    except (ModelRequestError, TimeoutError) as exc:
        job.error = str(exc)
    except Exception:
        # Unexpected transport failures must not expose credentials in the popup.
        job.error = "The model connection test failed. Review the provider settings."
    finally:
        job.finished_at = time.monotonic()
        job.done.set()


class SendAgentProviderTest(bpy.types.Operator):
    bl_idname = "bas.send_agent_provider_test"
    bl_label = "Send hi"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    test_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    model_key: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        job = _CONNECTION_TESTS.get(self.test_id)
        if job is None or job.running:
            return {"CANCELLED"}
        model = next((item for item in job.models if item.key == self.model_key), None)
        if model is None:
            self.report({"ERROR"}, _op("Choose a model to test"))
            return {"CANCELLED"}
        job.cancel.clear()
        job.done.clear()
        job.reply = job.error = ""
        job.model_label = model.model_id
        job.started_at = time.monotonic()
        job.finished_at = None
        job.running = True

        def poll() -> float | None:
            if job.cancel.is_set():
                return None
            if job.done.is_set():
                job.running = False
            if job.region is not None:
                try:
                    job.region.tag_refresh_ui()
                except ReferenceError:
                    job.cancel.set()
                    return None
            return 0.1 if job.running else None

        threading.Thread(
            target=_run_connection_test, args=(job, model),
            name="AgentProviderConnectionTest", daemon=True,
        ).start()
        bpy.app.timers.register(poll, first_interval=0.1)
        return {"FINISHED"}


class TestAgentProviderConnection(bpy.types.Operator):
    bl_idname = "bas.test_agent_provider_connection"
    bl_label = "Test Provider Connection"
    bl_description = "Test the selected provider without changing its configured models"
    bl_options = {"INTERNAL"}
    bl_translation_context = OPS_TCTX

    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    model_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    test_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    test_model: bpy.props.EnumProperty(name="Model", items=_test_model_items, options={"SKIP_SAVE"}, translation_context=PROP_TCTX)
    _job: _ConnectionTest | None = None

    def invoke(self, context: bpy.types.Context, _event: bpy.types.Event) -> set[str]:
        if self.provider_name == OFFICIAL_PROVIDER_NAME:
            official = OfficialProvider.get_instance()
            if not official.logged_in():
                self.report({"ERROR"}, _op("Sign in to test official models"))
                return {"CANCELLED"}
        models = tuple(
            model for model in AgentConfig().list_all_models()
            if model.provider == self.provider_name
        )
        if not models:
            self.report({"ERROR"}, _op("No models available to test. Fetch or add a model first."))
            return {"CANCELLED"}
        self.test_id = uuid4().hex
        job = _ConnectionTest(models, tuple(
            (model.key, model.label, model.model_id, index)
            for index, model in enumerate(models)
        ))
        self._job = job
        _CONNECTION_TESTS[self.test_id] = job
        self.test_model = next(
            (model.key for model in models if model.model_id == self.model_id), models[0].key,
        )
        return track_dialog(self, context.window_manager.invoke_props_dialog(
            self, width=560, confirm_text=_T("Close"),
        ))

    def check(self, _context: bpy.types.Context) -> bool:
        # Rebind the send button when the model dropdown changes.
        return True

    def draw(self, _context: bpy.types.Context) -> None:
        job = self._job
        if job is None:
            return
        job.region = _context.region_popup
        layout = self.layout
        layout.label(text=self.provider_name)
        controls = layout.column()
        controls.enabled = not job.running
        controls.prop(self, "test_model")
        layout.label(text=_T("This sends a real request and may incur charges."), icon="INFO")
        send = controls.operator("bas.send_agent_provider_test", text=_T("Send hi"), icon="PLAY")
        send.test_id = self.test_id
        send.model_key = self.test_model
        if job.started_at is not None:
            layout.label(text=_T("Elapsed: {seconds:.1f} s").format(seconds=job.elapsed_seconds))
        if job.running:
            layout.label(text=_T("Waiting for model reply…"), icon="TIME")
        elif job.done.is_set():
            result = layout.box()
            result.alert = bool(job.error)
            result.label(text=_T("Test failed" if job.error else "Model reply"))
            result.label(text=job.model_label, translate=False)
            for paragraph in (_T(job.error) if job.error else job.reply).splitlines():
                for line in textwrap.wrap(paragraph, width=42) or [""]:
                    result.label(text=line, translate=False)

    def execute(self, _context: bpy.types.Context) -> set[str]:
        self._close()
        return {"FINISHED"}

    def cancel(self, _context: bpy.types.Context) -> None:
        self._close()

    def _close(self) -> None:
        job = _CONNECTION_TESTS.pop(self.test_id, None)
        if job is not None:
            job.cancel.set()


classes = (
    EditAgentProvider,
    RemoveAgentProvider,
    EditAgentModel,
    SetDefaultAgentModel,
    ToggleAgentModelEnabled,
    ToggleOfficialAgentModels,
    ConfirmSharedPromptReverse,
    SetOfficialAgentApiMode,
    RefreshOfficialAgentModels,
    RemoveAgentModel,
    DiscoverAgentModels,
    SendAgentProviderTest,
    TestAgentProviderConnection,
)
