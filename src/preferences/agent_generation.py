"""Global generation routing and service-backed model preferences."""

from __future__ import annotations

from collections.abc import Callable

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n import PROP_TCTX, STUDIO_TCTX
from ..studio.account import Account
from ..studio.agent import AgentService, refresh_builtin_mcp_tools
from ..studio.agent.config import AgentConfig
from ..studio.config.model_registry import ModelRegistry


_TRANSLATION_CONTEXT = {"translation_context": PROP_TCTX}
_PACKAGE_SOURCE_TRANSLATION_CONTEXT = {"translation_context": STUDIO_TCTX}
_PACKAGE_SOURCE_ITEMS = (
    ("auto", "Auto", "Choose package sources from the Blender interface language"),
    ("official", "Official sources", "Download packages from official sources"),
    ("china", "China mirrors", "Download packages from China mirrors"),
    (
        "custom",
        "Custom (agent_config.json)",
        "Use package sources configured in agent_config.json",
    ),
)
_PACKAGE_SOURCE_IDENTIFIERS = tuple(item[0] for item in _PACKAGE_SOURCE_ITEMS)
_ROUTE_ITEMS = (
    ("auto", "Auto", "Let the Agent select the most suitable generation source"),
    (
        "builtin_first",
        "Built-in First",
        "Prefer InfHeartOS generation unless explicitly overridden",
    ),
    (
        "builtin_only",
        "Built-in Only",
        "Disable matching external generation tools",
    ),
)
_ROUTE_IDENTIFIERS = tuple(item[0] for item in _ROUTE_ITEMS)
_FALLBACK_ITEMS = (
    ("ask", "Ask", "Ask before falling back to an external generator"),
    ("auto", "Automatic fallback", "Allow fallback after a built-in request fails"),
    ("never", "Never", "Never fall back to an external generator"),
)
_FALLBACK_IDENTIFIERS = tuple(item[0] for item in _FALLBACK_ITEMS)
_MODEL_ITEM_CACHE: dict[str, tuple[tuple[str, str, str], ...]] = {}
_MODEL_ITEM_HISTORY: list[tuple[tuple[str, str, str], ...]] = []
_SERVICE_DEFAULT = "__SERVICE_DEFAULT__"
_VISION_UNSET = "__VISION_UNSET__"


def _P(message: str) -> str:
    return iface(message, msgctxt=PROP_TCTX)


def _config():
    return AgentService.get_instance().config


def _refresh_builtin_generation_tools(config: AgentConfig) -> None:
    try:
        refresh_builtin_mcp_tools(config)
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"BlenderAIStudio built-in generation routing refresh failed: {exc}")


def _enum_value(value: int | str, identifiers: tuple[str, ...], fallback: str) -> str:
    if isinstance(value, str):
        return value if value in identifiers else fallback
    try:
        return identifiers[int(value)]
    except (IndexError, TypeError, ValueError):
        return fallback


def _get_route(generation_type: str) -> int:
    value = _config().generation_route(generation_type)
    try:
        return _ROUTE_IDENTIFIERS.index(value)
    except ValueError:
        return 1


def _set_route(generation_type: str, value: int | str) -> None:
    mode = _enum_value(value, _ROUTE_IDENTIFIERS, "builtin_first")
    try:
        config = _config()
        config.set_generation_route(generation_type, mode)
        _refresh_builtin_generation_tools(config)
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio generation routing update failed: {exc}")


def _get_image_route(_self) -> int:
    return _get_route("IMAGE_GENERATION")


def _set_image_route(_self, value: int | str) -> None:
    _set_route("IMAGE_GENERATION", value)


def _get_video_route(_self) -> int:
    return _get_route("VIDEO_GENERATION")


def _set_video_route(_self, value: int | str) -> None:
    _set_route("VIDEO_GENERATION", value)


def _get_model_route(_self) -> int:
    return _get_route("MODEL_GENERATION")


def _set_model_route(_self, value: int | str) -> None:
    _set_route("MODEL_GENERATION", value)


def _get_fallback(_self) -> int:
    value = _config().generation_fallback
    try:
        return _FALLBACK_IDENTIFIERS.index(value)
    except ValueError:
        return 0


def _set_fallback(_self, value: int | str) -> None:
    mode = _enum_value(value, _FALLBACK_IDENTIFIERS, "ask")
    try:
        config = _config()
        config.set_generation_fallback(mode)
        _refresh_builtin_generation_tools(config)
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio generation fallback update failed: {exc}")


def _get_package_source(_self: bpy.types.AddonPreferences) -> int:
    value = str(_config().mcp_runtime_settings().get("network_preset") or "auto")
    try:
        return _PACKAGE_SOURCE_IDENTIFIERS.index(value)
    except ValueError:
        return 0


def _set_package_source(
    _self: bpy.types.AddonPreferences,
    value: int | str,
) -> None:
    preset = _enum_value(value, _PACKAGE_SOURCE_IDENTIFIERS, "auto")
    try:
        AgentService.get_instance().set_mcp_runtime_settings(
            network_preset=preset,
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"BlenderAIStudio package source update failed: {exc}")


def _generation_model_items(generation_type: str) -> tuple[tuple[str, str, str], ...]:
    items: list[tuple[str, str, str]] = [
        (
            _SERVICE_DEFAULT,
            _P("Follow Service Default"),
            _P("Automatically use the current service default model"),
        )
    ]
    try:
        models = ModelRegistry.get_instance().list_models(category=generation_type)
        items.extend(
            (model.catalog_key, model.model_name, model.provider)
            for model in models
        )
    except Exception as exc:  # noqa: BLE001 - keep preferences usable offline
        print(f"BlenderAIStudio generation model list failed: {exc}")
    selected = _config().generation_default_model(generation_type)
    if selected and all(identifier != selected for identifier, _label, _description in items):
        items.append(
            (
                selected,
                _P("{model} (Unavailable)").format(model=selected),
                _P("The saved model is not currently available"),
            )
        )
    cached = tuple(items)
    previous = _MODEL_ITEM_CACHE.get(generation_type)
    if cached != previous:
        _MODEL_ITEM_CACHE[generation_type] = cached
        _MODEL_ITEM_HISTORY.append(cached)
        return cached
    return previous


def _model_items_callback(
    generation_type: str,
) -> Callable[
    [bpy.types.AddonPreferences, bpy.types.Context | None],
    tuple[tuple[str, str, str], ...],
]:
    def items(
        _self: bpy.types.AddonPreferences,
        _context: bpy.types.Context | None,
    ) -> tuple[tuple[str, str, str], ...]:
        return _generation_model_items(generation_type)

    return items


def _get_generation_model(generation_type: str) -> int:
    selected = _config().generation_default_model(generation_type) or _SERVICE_DEFAULT
    identifiers = tuple(item[0] for item in _generation_model_items(generation_type))
    try:
        return identifiers.index(selected)
    except ValueError:
        return 0


def _set_generation_model(generation_type: str, value: int | str) -> None:
    items = _generation_model_items(generation_type)
    identifiers = tuple(item[0] for item in items)
    selected = _enum_value(value, identifiers, _SERVICE_DEFAULT)
    model_key = "" if selected == _SERVICE_DEFAULT else selected
    try:
        if model_key:
            model = ModelRegistry.get_instance().get_model_by_catalog_key(model_key)
            if model.category != generation_type:
                raise ValueError("Selected model has the wrong generation type")
        config = _config()
        config.set_generation_default_model(generation_type, model_key)
        _refresh_builtin_generation_tools(config)
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio generation model update failed: {exc}")


def _get_image_model(_self: bpy.types.AddonPreferences) -> int:
    return _get_generation_model("IMAGE_GENERATION")


def _line_art_model_items(
    prefs: bpy.types.AddonPreferences,
    _context: bpy.types.Context | None,
) -> tuple[tuple[str, str, str], ...]:
    models = ModelRegistry.get_instance().list_models(category="IMAGE_GENERATION")
    items = [(model.model_name, model.model_name, model.provider) for model in models if not model.image_text_only]
    selected = prefs.line_art_model_name
    if not any(item[0] == selected for item in items):
        items.append((selected, _P("{model} (Unavailable)").format(model=selected),
                      _P("The saved model is not currently available")))
    cached = tuple(items)
    previous = _MODEL_ITEM_CACHE.get("line_art_model")
    if cached != previous:
        _MODEL_ITEM_CACHE["line_art_model"] = cached
        _MODEL_ITEM_HISTORY.append(cached)
        return cached
    return previous


def _get_line_art_model(prefs: bpy.types.AddonPreferences) -> int:
    selected = prefs.line_art_model_name
    return next(index for index, item in enumerate(_line_art_model_items(prefs, None))
                if item[0] == selected)


def _set_line_art_model(prefs: bpy.types.AddonPreferences, value: int) -> None:
    items = _line_art_model_items(prefs, None)
    if 0 <= value < len(items):
        if prefs.line_art_model_name != items[value][0]:
            prefs.line_art_channel_name = ""
        prefs.line_art_model_name = items[value][0]


def _line_art_channel_items(
    prefs: bpy.types.AddonPreferences,
    _context: bpy.types.Context | None,
) -> tuple[tuple[str, str, str], ...]:
    registry = ModelRegistry.get_instance()
    model_name = prefs.line_art_model_name
    items = [("__CURRENT__", _P("Follow Model Channel"), "")]
    items.extend((channel.channel, channel.channel, "")
                 for channel in registry.get_image_channels(model_name)
                 if not registry.route_unavailable_reason(model_name, channel.channel))
    selected = prefs.line_art_channel_name
    if selected and not any(item[0] == selected for item in items):
        items.append((selected, _P("{model} (Unavailable)").format(model=selected), ""))
    cached = tuple(items)
    previous = _MODEL_ITEM_CACHE.get("line_art_channel")
    if cached != previous:
        _MODEL_ITEM_CACHE["line_art_channel"] = cached
        _MODEL_ITEM_HISTORY.append(cached)
        return cached
    return previous


def _get_line_art_channel(prefs: bpy.types.AddonPreferences) -> int:
    selected = prefs.line_art_channel_name or "__CURRENT__"
    return next(index for index, item in enumerate(_line_art_channel_items(prefs, None))
                if item[0] == selected)


def _set_line_art_channel(prefs: bpy.types.AddonPreferences, value: int) -> None:
    items = _line_art_channel_items(prefs, None)
    if 0 <= value < len(items):
        selected = items[value][0]
        prefs.line_art_channel_name = "" if selected == "__CURRENT__" else selected


def _set_image_model(_self: bpy.types.AddonPreferences, value: int | str) -> None:
    _set_generation_model("IMAGE_GENERATION", value)


def _get_video_model(_self: bpy.types.AddonPreferences) -> int:
    return _get_generation_model("VIDEO_GENERATION")


def _set_video_model(_self: bpy.types.AddonPreferences, value: int | str) -> None:
    _set_generation_model("VIDEO_GENERATION", value)


def _get_3d_model(_self: bpy.types.AddonPreferences) -> int:
    return _get_generation_model("MODEL_GENERATION")


def _set_3d_model(_self: bpy.types.AddonPreferences, value: int | str) -> None:
    _set_generation_model("MODEL_GENERATION", value)


def _vision_model_items(
    _self: bpy.types.AddonPreferences,
    _context: bpy.types.Context | None,
) -> tuple[tuple[str, str, str], ...]:
    config = _config()
    items: list[tuple[str, str, str]] = [
        (
            _VISION_UNSET,
            _P("Not selected"),
            _P("Choose a vision model before using visual tools"),
        )
    ]
    items.extend(
        (model.key, f"{model.provider} / {model.label}", model.model_id)
        for model in config.list_models()
        if model.supports_vision
    )
    selected = config.model_service_settings()["vision_model"]
    if selected and all(identifier != selected for identifier, _label, _description in items):
        items.append(
            (
                selected,
                _P("{model} (Unavailable)").format(model=selected),
                _P("The saved model is not currently available"),
            )
        )
    cached = tuple(items)
    previous = _MODEL_ITEM_CACHE.get("vision_model")
    if cached != previous:
        _MODEL_ITEM_CACHE["vision_model"] = cached
        _MODEL_ITEM_HISTORY.append(cached)
        return cached
    return previous


def _get_vision_model(_self: bpy.types.AddonPreferences) -> int:
    selected = _config().model_service_settings()["vision_model"] or _VISION_UNSET
    identifiers = tuple(item[0] for item in _vision_model_items(_self, None))
    try:
        return identifiers.index(selected)
    except ValueError:
        return 0


def _set_vision_model(
    _self: bpy.types.AddonPreferences,
    value: int | str,
) -> None:
    identifiers = tuple(item[0] for item in _vision_model_items(_self, None))
    selected = _enum_value(value, identifiers, _VISION_UNSET)
    model_key = "" if selected == _VISION_UNSET else selected
    try:
        config = _config()
        if model_key:
            model = config.resolve_model(model_key)
            if model is None or not model.supports_vision:
                raise ValueError("Selected prompt reverse model must support image input")
        config.set_model_service_settings(vision_model=model_key)
    except (OSError, ValueError) as exc:
        print(f"BlenderAIStudio vision model update failed: {exc}")


class AgentGenerationPreferences:
    line_art_channel_name: bpy.props.StringProperty(default="", options={'HIDDEN'})
    line_art_channel: bpy.props.EnumProperty(
        name="View Extraction Channel",
        items=_line_art_channel_items,
        get=_get_line_art_channel,
        set=_set_line_art_channel,
        **_TRANSLATION_CONTEXT,
    )
    line_art_model_name: bpy.props.StringProperty(
        default="NanoBanana2",
        options={'HIDDEN'},
    )
    line_art_model: bpy.props.EnumProperty(
        name="View Extraction Model",
        items=_line_art_model_items,
        get=_get_line_art_model,
        set=_set_line_art_model,
        **_TRANSLATION_CONTEXT,
    )
    agent_package_source: bpy.props.EnumProperty(
        name="Package sources",
        description="Choose the package sources used by Agent runtime downloads",
        items=_PACKAGE_SOURCE_ITEMS,
        get=_get_package_source,
        set=_set_package_source,
        **_PACKAGE_SOURCE_TRANSLATION_CONTEXT,
    )
    inherit_params_on_model_switch: bpy.props.BoolProperty(
        name="Keep Prompt, References, and Parameters When Switching Models",
        description=(
            "When enabled, carry the current prompt, reference assets, and "
            "compatible parameters when switching models in image, video, or "
            "3D generation; when disabled, keep the target model's own saved state"
        ),
        default=True,
        **_TRANSLATION_CONTEXT,
    )

    generation_image_route: bpy.props.EnumProperty(
        name="Image Source",
        items=_ROUTE_ITEMS,
        get=_get_image_route,
        set=_set_image_route,
        **_TRANSLATION_CONTEXT,
    )
    generation_video_route: bpy.props.EnumProperty(
        name="Video Source",
        items=_ROUTE_ITEMS,
        get=_get_video_route,
        set=_set_video_route,
        **_TRANSLATION_CONTEXT,
    )
    generation_model_route: bpy.props.EnumProperty(
        name="3D Model Source",
        items=_ROUTE_ITEMS,
        get=_get_model_route,
        set=_set_model_route,
        **_TRANSLATION_CONTEXT,
    )
    generation_fallback: bpy.props.EnumProperty(
        name="External Fallback",
        items=_FALLBACK_ITEMS,
        get=_get_fallback,
        set=_set_fallback,
        **_TRANSLATION_CONTEXT,
    )
    generation_default_image_model: bpy.props.EnumProperty(
        name="Image",
        description="Default built-in image generation model",
        items=_model_items_callback("IMAGE_GENERATION"),
        get=_get_image_model,
        set=_set_image_model,
        **_TRANSLATION_CONTEXT,
    )
    generation_default_video_model: bpy.props.EnumProperty(
        name="Video",
        description="Default built-in video generation model",
        items=_model_items_callback("VIDEO_GENERATION"),
        get=_get_video_model,
        set=_set_video_model,
        **_TRANSLATION_CONTEXT,
    )
    generation_default_3d_model: bpy.props.EnumProperty(
        name="3D Model",
        description="Default built-in 3D generation model",
        items=_model_items_callback("MODEL_GENERATION"),
        get=_get_3d_model,
        set=_set_3d_model,
        **_TRANSLATION_CONTEXT,
    )
    generation_default_vision_model: bpy.props.EnumProperty(
        name="Vision Model",
        description="Default model for image-to-prompt, text editing in images, and other visual features",
        items=_vision_model_items,
        get=_get_vision_model,
        set=_set_vision_model,
        **_TRANSLATION_CONTEXT,
    )

    def generation_default_model_items(
        self, generation_type: str,
    ) -> tuple[tuple[str, str, str], ...]:
        """Share the RNA catalog with Studio without importing preferences there."""
        return _generation_model_items(generation_type)

    def draw_generation_routing(self, layout: bpy.types.UILayout) -> None:
        box = layout.box()
        header = box.row(align=True)
        header.label(text=_P("Generation Routing"), icon="NODETREE")
        header.operator(
            "bas.refresh_generation_models",
            text="",
            icon="FILE_REFRESH",
        )
        box.prop(self, "generation_image_route")
        box.prop(self, "generation_video_route")
        box.prop(self, "generation_model_route")
        box.prop(self, "generation_fallback")

        model_box = box.box()
        model_box.label(text=_P("Built-in Default Models"), icon="OPTIONS")
        model_box.prop(self, "generation_default_image_model")
        model_box.prop(self, "generation_default_video_model")
        model_box.prop(self, "generation_default_3d_model")
        model_box.prop(self, "generation_default_vision_model")


class BAS_OT_refresh_generation_models(bpy.types.Operator):
    bl_idname = "bas.refresh_generation_models"
    bl_label = "Refresh Generation Models"
    bl_options = {"INTERNAL"}

    def execute(self, _context):
        account = Account.get_instance()
        if not account.is_logged_in():
            self.report({"WARNING"}, _P("Sign in before refreshing generation models."))
            return {"CANCELLED"}
        account.fetch_model_list(force=True)
        self.report({"INFO"}, _P("Generation model refresh started."))
        return {"FINISHED"}


def agent_generation_classes() -> tuple[type[bpy.types.Operator], ...]:
    return (
        BAS_OT_refresh_generation_models,
    )


__all__ = ["AgentGenerationPreferences", "agent_generation_classes"]
