"""Agent provider/model section for Blender add-on preferences."""

from __future__ import annotations

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import _T, PROP_TCTX
from ..studio.agent.config import (
    OFFICIAL_PROVIDER_NAME,
    AgentConfig,
    ModelOption,
)
from ..studio.agent.official_provider import SOURCE_LIVE, OfficialProvider


_CONFIG: AgentConfig | None = None
_CONFIG_FILE_STATE: tuple[int, int] | None = None
_PROVIDER_ITEMS_CACHE: tuple[tuple[str, str, str, int], ...] = ()
_PROVIDER_ITEM_IDS: dict[str, int] = {OFFICIAL_PROVIDER_NAME: 0}
_PROVIDER_ITEMS_SIGNATURE: tuple[tuple[str, str, str], ...] = ()
# Blender keeps raw pointers to dynamic EnumProperty strings. Retain every
# published tuple for the process lifetime so a redraw/config refresh cannot
# leave RNA pointing at strings already reclaimed by Python.
_PROVIDER_ITEMS_HISTORY: list[tuple[tuple[str, str, str, int], ...]] = []
_OFFICIAL_API_MODE_STORAGE = {
    "RESPONSES": "responses",
    "CHAT_COMPLETIONS": "chat_completions",
}


def _ui_icon(name: str) -> str:
    # Circular during preferences package registration.
    from . import ui_icon

    return ui_icon(name)


def _config_file_state(config: AgentConfig) -> tuple[int, int]:
    try:
        stat = config.config_path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return 0, 0


def _get_config() -> AgentConfig:
    global _CONFIG, _CONFIG_FILE_STATE
    if _CONFIG is None:
        _CONFIG = AgentConfig()
        _CONFIG_FILE_STATE = _config_file_state(_CONFIG)
    else:
        state = _config_file_state(_CONFIG)
        if state != _CONFIG_FILE_STATE:
            _CONFIG.reload()
            _CONFIG_FILE_STATE = _config_file_state(_CONFIG)
    return _CONFIG


def _provider_items(
    _self: "AgentProviderPreferences",
    _context: bpy.types.Context,
) -> tuple[tuple[str, str, str, int], ...]:
    global _PROVIDER_ITEMS_CACHE, _PROVIDER_ITEMS_SIGNATURE
    config = _get_config()
    signature: list[tuple[str, str, str]] = [
        (
            OFFICIAL_PROVIDER_NAME,
            "Official Models (Genesis CP)",
            "Billed in Genesis CP exchanged from Tripo credits",
        )
    ]
    signature.extend(
        (
            str(provider.get("name", "")),
            str(provider.get("name", "")),
            str(provider.get("base_url", "")),
        )
        for provider in config.list_provider_configs()
        if str(provider.get("name", "")).strip()
    )
    resolved = tuple(signature)
    if resolved != _PROVIDER_ITEMS_SIGNATURE:
        _PROVIDER_ITEMS_SIGNATURE = resolved
        for name, _label, _description in resolved:
            if name not in _PROVIDER_ITEM_IDS:
                _PROVIDER_ITEM_IDS[name] = len(_PROVIDER_ITEM_IDS)
        _PROVIDER_ITEMS_CACHE = tuple(
            (*item, _PROVIDER_ITEM_IDS[item[0]]) for item in resolved
        )
        _PROVIDER_ITEMS_HISTORY.append(_PROVIDER_ITEMS_CACHE)
    return _PROVIDER_ITEMS_CACHE


class BAS_PG_agent_model_row(bpy.types.PropertyGroup):
    provider_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    model_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    display_name: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    enabled: bpy.props.BoolProperty(default=True, options={"HIDDEN", "SKIP_SAVE"})
    supports_vision: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    api_mode: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    api_mode_key: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    api_mode_is_automatic: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})
    reasoning: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    reasoning_levels: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    is_default: bpy.props.BoolProperty(default=False, options={"HIDDEN", "SKIP_SAVE"})


def _model_item_columns(
    layout: bpy.types.UILayout,
    *,
    show_vision: bool,
    show_api_mode: bool,
    show_reasoning: bool,
) -> dict[str, bpy.types.UILayout]:
    # Every row uses the same boundaries, including rows with empty metadata.
    metadata = tuple(
        (name, width)
        for name, width, visible in (
            ("vision", 0.10, show_vision),
            ("api_mode", 0.18, show_api_mode),
            ("reasoning", 0.29, show_reasoning),
        )
        if visible
    )
    columns = (("name", 1.0 - sum(width for _, width in metadata)), *metadata)
    remaining_width = 1.0
    remaining_layout = layout
    result: dict[str, bpy.types.UILayout] = {}
    for index, (name, width) in enumerate(columns):
        if index == len(columns) - 1:
            result[name] = remaining_layout.column(align=True)
        else:
            split = remaining_layout.split(factor=width / remaining_width, align=True)
            result[name] = split.column(align=True)
            remaining_layout = split.column(align=True)
        remaining_width -= width
    return result


class BAS_UL_agent_models(bpy.types.UIList):
    bl_idname = "BAS_UL_agent_models"

    api_filter: bpy.props.EnumProperty(
        name="API Mode",
        items=(
            ("ALL", "All API Modes", ""),
            ("AUTO", "Automatic / Inherit", ""),
            ("RESPONSES", "Responses", ""),
            ("CHAT_COMPLETIONS", "Chat Completions", ""),
        ),
        default="ALL",
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    vision_filter: bpy.props.EnumProperty(
        name="Vision",
        items=(
            ("ALL", "All Vision Modes", ""),
            ("VISION", "Supports Vision", ""),
            ("TEXT", "Text Only", ""),
        ),
        default="ALL",
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    reasoning_filter: bpy.props.EnumProperty(
        name="Reasoning",
        items=(
            ("ALL", "All Reasoning Levels", ""),
            ("SUPPORTED", "Reasoning Supported", ""),
            ("UNSUPPORTED", "No Reasoning", ""),
            ("NONE", "none", ""),
            ("MINIMAL", "minimal", ""),
            ("LOW", "low", ""),
            ("MEDIUM", "medium", ""),
            ("HIGH", "high", ""),
            ("XHIGH", "xhigh", ""),
            ("MAX", "max", ""),
        ),
        default="ALL",
        options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )

    def draw_item(
        self,
        _context: bpy.types.Context,
        layout: bpy.types.UILayout,
        data: bpy.types.AddonPreferences,
        item: BAS_PG_agent_model_row,
        _icon: int,
        _active_data: bpy.types.AddonPreferences,
        _active_property: str,
        _index: int,
        _flt_flag: int,
    ) -> None:
        row = layout.row(align=True)
        content_split = row.split(factor=0.90, align=True)
        content = content_split.row(align=True)
        actions = content_split.row(align=True)

        toggle_split = content.split(factor=0.045, align=True)
        toggle_column = toggle_split.row(align=True)
        fields = toggle_split.row(align=True)
        toggle = toggle_column.operator(
            "bas.toggle_agent_model_enabled",
            text="",
            icon=_ui_icon("CHECKBOX_HLT" if item.enabled else "CHECKBOX_DEHLT"),
            depress=item.enabled,
        )
        toggle.provider_name = item.provider_name
        toggle.model_id = item.model_id
        toggle.enabled = not item.enabled
        label = item.display_name
        if item.display_name != item.model_id:
            label = f"{item.display_name}  ·  {item.model_id}"

        columns = _model_item_columns(
            fields,
            show_vision=data.agent_model_show_vision,
            show_api_mode=data.agent_model_show_api_mode,
            show_reasoning=data.agent_model_show_reasoning,
        )
        columns["name"].label(text=label, icon=_ui_icon("VIEW3D"), translate=False)
        if data.agent_model_show_vision:
            columns["vision"].label(
                text=_T("Vision") if item.supports_vision else "",
                icon=_ui_icon("IMAGE_DATA" if item.supports_vision else "BLANK1"),
            )
        if data.agent_model_show_api_mode:
            columns["api_mode"].label(text=item.api_mode, translate=False)
        if data.agent_model_show_reasoning:
            columns["reasoning"].label(text=item.reasoning, translate=False)

        default = actions.operator(
            "bas.set_default_agent_model",
            text="",
            icon=_ui_icon("SOLO_ON" if item.is_default else "SOLO_OFF"),
            depress=item.is_default,
        )
        default.provider_name = item.provider_name
        default.model_id = item.model_id
        editable = item.provider_name != OFFICIAL_PROVIDER_NAME
        edit_row = actions.row(align=True)
        edit_row.enabled = editable
        edit = edit_row.operator("bas.edit_agent_model", text="", icon=_ui_icon("OPTIONS"))
        edit.provider_name = item.provider_name
        edit.original_model_id = item.model_id
        remove_row = actions.row(align=True)
        remove_row.enabled = editable
        remove = remove_row.operator("bas.remove_agent_model", text="", icon=_ui_icon("X"))
        remove.provider_name = item.provider_name
        remove.model_id = item.model_id

    def draw_filter(
        self,
        _context: bpy.types.Context,
        layout: bpy.types.UILayout,
    ) -> None:
        filter_row = layout.row(align=True)
        filter_row.prop(self, "api_filter", text="")
        filter_row.prop(self, "vision_filter", text="")
        filter_row.prop(self, "reasoning_filter", text="")

    def filter_items(
        self,
        _context: bpy.types.Context,
        data: bpy.types.AddonPreferences,
        _property: str,
    ) -> tuple[list[int], list[int]]:
        search = str(data.agent_model_search or "").strip().casefold()
        api_filter = str(self.api_filter or "ALL")
        vision_filter = str(self.vision_filter or "ALL")
        reasoning_filter = str(self.reasoning_filter or "ALL").lower()
        flags: list[int] = []
        for item in data.agent_model_rows:
            searchable = f"{item.display_name} {item.model_id}".casefold()
            visible = not search or search in searchable
            if api_filter == "AUTO":
                visible = visible and item.api_mode_is_automatic
            elif api_filter != "ALL":
                visible = visible and item.api_mode_key == api_filter
            if vision_filter == "VISION":
                visible = visible and item.supports_vision
            elif vision_filter == "TEXT":
                visible = visible and not item.supports_vision
            levels = {
                value for value in item.reasoning_levels.split(",") if value
            }
            if reasoning_filter == "supported":
                visible = visible and bool(levels)
            elif reasoning_filter == "unsupported":
                visible = visible and not levels
            elif reasoning_filter != "all":
                visible = visible and reasoning_filter in levels
            flags.append(self.bitflag_filter_item if visible else 0)
        return flags, []


class AgentProviderPreferences:
    agent_provider_selection: bpy.props.EnumProperty(
        name="Provider", items=_provider_items, options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    agent_model_search: bpy.props.StringProperty(
        name="Search Models", default="", options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    agent_model_show_api_mode: bpy.props.BoolProperty(
        name="API Mode", default=True, options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    agent_model_show_vision: bpy.props.BoolProperty(
        name="Vision", default=True, options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    agent_model_show_reasoning: bpy.props.BoolProperty(
        name="Reasoning", default=True, options={"SKIP_SAVE"},
        translation_context=PROP_TCTX,
    )
    agent_model_index: bpy.props.IntProperty(default=0, options={"SKIP_SAVE"})
    agent_model_rows: bpy.props.CollectionProperty(
        type=BAS_PG_agent_model_row, options={"SKIP_SAVE"}
    )
    agent_model_rows_signature: bpy.props.StringProperty(
        default="", options={"HIDDEN", "SKIP_SAVE"}
    )


def _selected_provider(preferences: AgentProviderPreferences) -> str:
    available = [item[0] for item in _provider_items(preferences, bpy.context)]
    selected = str(preferences.agent_provider_selection or "")
    return selected if selected in available else (available[0] if available else "")


def _sync_model_rows(
    preferences: AgentProviderPreferences,
    provider_name: str,
    config: AgentConfig,
) -> None:
    models = [
        model
        for model in config.list_all_models()
        if model.provider == provider_name
    ]
    signature = repr(
        (
            provider_name,
            config.default_model_key,
            tuple((model.key, config.model_enabled(model.key)) for model in models),
            tuple(
                (model.key, model.label, model.api_mode, model.api_mode_setting,
                 model.supports_vision, model.reasoning_levels)
                for model in models
            ),
        )
    )
    if preferences.agent_model_rows_signature == signature:
        return
    preferences.agent_model_rows.clear()
    for model in models:
        row = preferences.agent_model_rows.add()
        _populate_model_row(row, model, config)
    preferences.agent_model_rows_signature = signature
    preferences.agent_model_index = min(
        max(0, preferences.agent_model_index),
        max(0, len(preferences.agent_model_rows) - 1),
    )


def _populate_model_row(
    row: BAS_PG_agent_model_row, model: ModelOption, config: AgentConfig
) -> None:
    row.provider_name = model.provider
    row.model_id = model.model_id
    row.display_name = model.label
    row.enabled = config.model_enabled(model.key)
    row.supports_vision = model.supports_vision
    row.api_mode = _api_mode_label(model.api_mode, inherit=True)
    row.api_mode_key = _api_mode_filter_key(model.api_mode)
    row.api_mode_is_automatic = _api_mode_filter_key(model.api_mode_setting) == "AUTO"
    row.reasoning_levels = ",".join(model.reasoning_levels)
    row.reasoning = (
        iface("Reasoning: {levels}").format(
            levels=", ".join(("auto", *model.reasoning_levels))
        )
        if model.reasoning_levels
        else ""
    )
    row.is_default = model.key == config.default_model_key


def draw_agent_provider_settings(
    layout: bpy.types.UILayout, preferences: AgentProviderPreferences
) -> None:
    config = _get_config()
    section = layout.box()
    header = section.row(align=True)
    header.label(text=iface("Model Providers"), icon=_ui_icon("NETWORK_DRIVE"))
    header.operator("bas.edit_agent_provider", text=iface("Add Provider"), icon=_ui_icon("ADD"))
    open_config = header.operator("wm.path_open", text="", icon=_ui_icon("FILE_FOLDER"))
    open_config.filepath = str(config.data_dir)
    if config.load_error:
        error_box = section.box()
        error_box.alert = True
        error_box.label(text=iface("agent_config.json is invalid"), icon=_ui_icon("ERROR"))
        error_box.label(text=config.load_error)
        return
    if config.model_service_settings()["reverse_legacy_pending"]:
        migration_box = section.box()
        migration_box.alert = True
        migration_box.label(
            text=_T("Legacy image-to-prompt service"),
            icon=_ui_icon("ERROR"),
        )
        migration_box.label(
            text=_T(
                "The legacy image-to-prompt service with fixed credit pricing will not switch services automatically. "
                "Before using image-to-prompt, confirm that billing will use the shared vision model."
            )
        )
        migration_box.operator(
            "bas.confirm_shared_prompt_reverse",
            text=_T("Use shared vision model"),
            icon=_ui_icon("CHECKMARK"),
        )

    provider_name = _selected_provider(preferences)
    if not provider_name:
        section.label(text=iface("No providers configured. Add one to enable Agent models."))
        return
    if preferences.agent_provider_selection != provider_name:
        preferences.agent_provider_selection = provider_name

    provider_row = section.row(align=True)
    provider_row.prop(preferences, "agent_provider_selection", text=iface("Provider"))
    provider_row.prop_enum(
        preferences,
        "agent_provider_selection",
        OFFICIAL_PROVIDER_NAME,
        text="",
        icon=_ui_icon("FUND"),
    )
    provider = config.get_provider_config(provider_name)
    if provider_name == OFFICIAL_PROVIDER_NAME:
        provider_row.operator(
            "bas.refresh_official_agent_models", text=iface("Refresh"), icon=_ui_icon("FILE_REFRESH")
        )
    else:
        fetch = provider_row.operator(
            "bas.discover_agent_models", text=iface("Fetch Models"), icon=_ui_icon("FILE_REFRESH")
        )
        fetch.provider_name = provider_name
        sync = provider_row.operator(
            "bas.discover_agent_models", text=_T("Sync Models"), icon=_ui_icon("FILE_REFRESH")
        )
        sync.provider_name = provider_name
        sync.replace_models = True

    _sync_model_rows(preferences, provider_name, config)
    selected_model = ""
    if 0 <= preferences.agent_model_index < len(preferences.agent_model_rows):
        selected_model = preferences.agent_model_rows[preferences.agent_model_index].model_id
    test = provider_row.operator(
        "bas.test_agent_provider_connection", text=iface("Test Connection"), icon=_ui_icon("CHECKMARK")
    )
    test.provider_name = provider_name
    test.model_id = selected_model
    if provider_name != OFFICIAL_PROVIDER_NAME:
        add_model = provider_row.operator("bas.edit_agent_model", text="", icon=_ui_icon("ADD"))
        add_model.provider_name = provider_name
        edit = provider_row.operator("bas.edit_agent_provider", text="", icon=_ui_icon("OPTIONS"))
        edit.original_name = provider_name
        remove = provider_row.operator("bas.remove_agent_provider", text="", icon=_ui_icon("X"))
        remove.provider_name = provider_name

    _draw_provider_details(section, provider_name, provider, config)
    display_row = section.row(align=True)
    display_row.prop(
        preferences,
        "agent_model_search",
        text="",
        icon=_ui_icon("VIEWZOOM"),
    )
    display_row.prop(preferences, "agent_model_show_api_mode", toggle=True)
    display_row.prop(preferences, "agent_model_show_vision", toggle=True)
    display_row.prop(preferences, "agent_model_show_reasoning", toggle=True)
    _sync_model_rows(preferences, provider_name, config)
    section.template_list(
        "BAS_UL_agent_models", provider_name, preferences, "agent_model_rows",
        preferences, "agent_model_index", rows=7, maxrows=12,
    )
    if not preferences.agent_model_rows:
        section.label(text=iface("No matching models."), icon=_ui_icon("INFO"))


def _draw_provider_details(
    layout: bpy.types.UILayout,
    provider_name: str,
    provider: dict | None,
    config: AgentConfig,
) -> None:
    is_official = provider_name == OFFICIAL_PROVIDER_NAME
    entry = provider or {}
    details = layout.column(align=True)
    base_url = (
        OFFICIAL_PROVIDER_NAME
        if is_official
        else str(entry.get("base_url", "")).strip()
    )
    details.label(text=iface("Base URL: {url}").format(url=base_url or iface("Not configured")))
    key_configured = (
        OfficialProvider.get_instance().logged_in()
        if is_official
        else bool(str(entry.get("api_key", "")).strip())
    )
    key_status = details.row(align=True)
    key_status.alignment = "LEFT"
    key_status.label(
        text=iface("API Key: {status}").format(
            status=iface("Configured") if key_configured else iface("Missing")
        ),
    )
    key_status.label(text="", icon=_ui_icon("CHECKMARK" if key_configured else "ERROR"))
    current_mode = (
        config.official_api_mode_setting
        if is_official
        else str(entry.get("api_mode", ""))
    )
    _draw_provider_api_mode(
        details,
        provider_name,
        current_mode,
        is_official=is_official,
    )
    if is_official:
        _draw_official_status(details)


def _draw_official_status(layout: bpy.types.UILayout) -> None:
    official = OfficialProvider.get_instance()
    snapshot = official.snapshot()
    if not official.logged_in():
        layout.label(
            text=iface("Sign in to the add-on account to use official models billed in Genesis CP."),
            icon=_ui_icon("INFO"),
        )
    if snapshot.refreshing:
        layout.label(text=iface("Refreshing model list..."), icon=_ui_icon("FILE_REFRESH"))
    elif snapshot.error:
        error_row = layout.row()
        error_row.alert = True
        error_row.label(text=snapshot.error, icon=_ui_icon("ERROR"))
    elif snapshot.source != SOURCE_LIVE:
        layout.label(
            text=iface("Model list not fetched yet; showing built-in defaults."),
            icon=_ui_icon("INFO"),
        )


def _draw_provider_api_mode(
    layout: bpy.types.UILayout,
    provider_name: str,
    current: str,
    *,
    is_official: bool,
) -> None:
    row = layout.row(align=True)
    row.label(text=iface("Default API Mode"))
    modes = (
        ("AUTO", "Automatic"),
        ("RESPONSES", "Responses"),
        ("CHAT_COMPLETIONS", "Chat Completions"),
    )
    normalized = str(current or "").strip().lower()
    for identifier, label in modes:
        selected = _OFFICIAL_API_MODE_STORAGE.get(identifier, "") == normalized
        button = row.operator("bas.set_official_agent_api_mode", text=iface(label), depress=selected)
        button.provider_name = provider_name
        button.api_mode = identifier
    if is_official and normalized == "chat_completions":
        warning = layout.row()
        warning.alert = True
        warning.label(
            text=iface(
                "Chat Completions is a compatibility fallback for official models. "
                "Responses is the validated path for reasoning summaries and images."
            ),
            icon=_ui_icon("ERROR"),
        )


def _api_mode_label(value: str | None, *, inherit: bool) -> str:
    mode = str(value or "").strip().lower()
    if mode == "responses":
        return "Responses"
    if mode in {"chat", "chat_completion", "chat_completions"}:
        return "Chat Completions"
    return iface("Inherit") if inherit else iface("Automatic")


def _api_mode_filter_key(value: str | None) -> str:
    mode = str(value or "").strip().lower().replace("-", "_")
    if mode in {"responses", "response"}:
        return "RESPONSES"
    if mode in {"chat", "chat_completion", "chat_completions"}:
        return "CHAT_COMPLETIONS"
    return "AUTO"


def agent_provider_preference_classes() -> tuple[type[bpy.types.Struct], ...]:
    return BAS_PG_agent_model_row, BAS_UL_agent_models


__all__ = [
    "AgentProviderPreferences",
    "agent_provider_preference_classes",
    "draw_agent_provider_settings",
]
