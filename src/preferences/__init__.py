import os
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING
from uuid import uuid4

import bpy
from bpy.app.translations import pgettext_iface as iface

from .agent_providers import (
    AgentProviderPreferences,
    agent_provider_preference_classes,
    draw_agent_provider_settings,
)
from .agent_generation import AgentGenerationPreferences, agent_generation_classes
from .agent_security import AgentSecurityPreferences, agent_security_classes
from .debug import Debug, cancel_virtual_asset_test
from .online_update import OnlineUpdate
from .place_tool_prefs import (
    BasPlaceToolAddonPreferenceProps,
    bas_place_tool_display_prefs_classes,
)
from .scatter_tool_prefs import (
    BasScatterToolAddonPreferenceProps,
    bas_scatter_tool_prefs_classes,
)
from .privacy import Privacy
from ..i18n import DEFAULT_TCTX, OPS_TCTX, PROP_TCTX, _T
from ..i18n.locales import (
    AUTOMATIC_LANGUAGE,
    LANGUAGE_NAMES,
    SUPPORTED_LOCALES,
    interface_language,
    set_interface_language,
)
from ..addon_identity import legacy_preferences_restoring
from ..studio.agent.mcp.errors import format_message
from ..logger import logger
from ..network import DEFAULT_PROXY_URL, configure_proxy
from ..notification.webhook import configure_webhook
from ..notification.webhook_providers import (
    DEFAULT_PROVIDER,
    WEBHOOK_PROVIDER_ITEMS,
)
from ..online_update_addon import UpdateService
from ..studio.agent import get_builtin_mcp_server
from ..studio.assets import AssetLibraryService
from ..studio.assets.paths import APP_DIR_NAME, app_data_dir
from ..studio.assets.library_move import MOVE_PHASE_LABELS
from ..utils import check_folder_writable_permission, mark_preferences_changed
from ..utils.cua_driver_installer import CuaDriverInstaller
from ..utils.computer_use_deps import cua_driver_status
from ..studio.audio.sound_manager import SoundManager, get_sound_theme_items
from ..studio.sound_theme_identity import DEFAULT_SOUND_THEME
from ..studio.gui.app.themes import theme_manager
from ... import __package__ as base_name

if TYPE_CHECKING:
    from ..studio.customization.theme_migration import ThemeIdentity

translation_context = {}
_UI_ICON_NAMES: frozenset[str] | None = None

_APPEND_BEHAVIOR_ITEMS = (
    (
        "followup",
        "Follow-up",
        "Deliver after the current Agent turn finishes",
    ),
    (
        "steer",
        "Steer",
        "Inject into the current Agent turn at the next tool boundary",
    ),
)

if bpy.app.version >= (4, 0, 0):
    translation_context["translation_context"] = PROP_TCTX


def _update_builtin_mcp_enabled(
    self: "BlenderAIStudioPref",
    _context: bpy.types.Context,
) -> None:
    server = get_builtin_mcp_server()
    if self.enable_builtin_mcp_server:
        server.start(self.builtin_mcp_port)
    else:
        server.stop()


def _update_builtin_mcp_port(
    self: "BlenderAIStudioPref",
    _context: bpy.types.Context,
) -> None:
    if not self.enable_builtin_mcp_server:
        return
    get_builtin_mcp_server().restart(self.builtin_mcp_port)


def ui_icon(name: str, fallback: str = "ERROR") -> str:
    global _UI_ICON_NAMES
    if _UI_ICON_NAMES is None:
        try:
            items = bpy.types.UILayout.bl_rna.functions["prop"].parameters["icon"].enum_items
            _UI_ICON_NAMES = frozenset(items.keys())
        except Exception:
            _UI_ICON_NAMES = frozenset()
    if name in _UI_ICON_NAMES:
        return name
    if fallback in _UI_ICON_NAMES:
        return fallback
    return "NONE"


_INTERFACE_LANGUAGES: tuple[str, ...] = (AUTOMATIC_LANGUAGE, *SUPPORTED_LOCALES)
_INTERFACE_LANGUAGE_ITEMS = [
    (AUTOMATIC_LANGUAGE, "Automatic", "Follow the operating system language", 0),
    *((code, LANGUAGE_NAMES[code], "", index) for index, code in enumerate(SUPPORTED_LOCALES, start=1)),
]


def _get_interface_language(_self: "BlenderAIStudioPref") -> int:
    return _INTERFACE_LANGUAGES.index(interface_language())


def _set_interface_language(_self: "BlenderAIStudioPref", value: int) -> None:
    language = _INTERFACE_LANGUAGES[value]
    # Switching reloads every translation and font; leave the draw or click
    # that asked for it first, the Studio settings center draws inside a GPU callback.
    bpy.app.timers.register(lambda: set_interface_language(language), first_interval=0.0)


def _update_proxy_settings(self, _context):
    configure_proxy(self.proxy_enabled, self.proxy_url)


def _update_webhook_settings(
    self: "BlenderAIStudioPref",
    _context: bpy.types.Context,
) -> None:
    configure_webhook(
        self.webhook_enabled,
        self.webhook_provider,
        self.webhook_url,
        self.webhook_secret,
    )


def _tag_studio_redraw(context) -> None:
    """Redraw open Studio viewports after a visual preference changes."""
    window_manager = getattr(context, "window_manager", None) or getattr(
        bpy.context, "window_manager", None
    )
    if window_manager is None:
        return
    try:
        for window in window_manager.windows:
            screen = getattr(window, "screen", None)
            if screen is None:
                continue
            for area in screen.areas:
                area.tag_redraw()
    except (AttributeError, RuntimeError):
        # Blender can update preferences while a window is closing.
        pass


def _update_corner_smoothing(
    self: "BlenderAIStudioPref",
    context,
) -> None:
    theme_manager.set_corner_smoothing(self.corner_smoothing)
    _tag_studio_redraw(context)


def _update_corner_radius_scale(self: "BlenderAIStudioPref", context) -> None:
    theme_manager.set_corner_radius_scale(self.corner_radius_scale)
    _tag_studio_redraw(context)


def _update_scene_toolbar_gap(self: "BlenderAIStudioPref", context) -> None:
    _tag_studio_redraw(context)


def _update_layer_tools_visibility(self: "BlenderAIStudioPref", context) -> None:
    """Native preference changes use the same durable display state as the OS menu."""
    from ..studio.agent.config import AgentConfig
    try:
        config = AgentConfig()
        visible = bool(self.show_tool_bar)
        if config.viewport_display_settings().get("layer_tools") is not visible:
            config.set_viewport_display_settings(layer_tools=visible)
    except (OSError, ValueError):
        logger.exception("Could not save layer tools visibility")
    _tag_studio_redraw(context)


def _update_ui_scale_mode(self: "BlenderAIStudioPref", context) -> None:
    _tag_studio_redraw(context)


def _update_asset_bench_card_size(
    _self: "BlenderAIStudioPref", context: bpy.types.Context,
) -> None:
    mark_preferences_changed()
    _tag_studio_redraw(context)


def _update_ui_pre_scale(self: "BlenderAIStudioPref", context) -> None:
    # Keep scripts and older preference controls compatible: adjusting their
    # existing scale property is an explicit choice of a custom interface size.
    if self.ui_scale_mode != "CUSTOM":
        self.ui_scale_mode = "CUSTOM"
    else:
        _tag_studio_redraw(context)


def _get_ui_scale_percent(self: "BlenderAIStudioPref") -> int:
    return round(float(self.ui_pre_scale) * 200.0)


def _set_ui_scale_percent(self: "BlenderAIStudioPref", value: int) -> None:
    self.ui_pre_scale = min(400, max(60, int(value))) / 200.0


def restore_recommended_display_layout(preferences, context, *, app=None) -> None:
    """Reset display choices through RNA, respecting Blender's save policy."""
    from ..studio.gui.window_bounds import reset_workbench_layout
    from ..studio.panels.app import AIStudio

    preferences.studio_left_panel_width = 0.0
    preferences.studio_right_panel_width = 0.0
    preferences.studio_discovery_panel_places = ""
    preferences.studio_master_move_panel_places = ""
    preferences.studio_companion_places = ""
    preferences.studio_panel_margin_top = 20.0
    preferences.studio_panel_margin_bottom = 20.0
    preferences.ui_scale_mode = "AUTO"
    mark_preferences_changed()
    # RNA choices are shared by all Studio hosts. Reset their live caches too,
    # and retain the caller while a newly created host is not yet registered.
    apps = list(AIStudio.list_apps())
    if app is not None and not any(candidate is app for candidate in apps):
        apps.append(app)
    for studio_app in apps:
        reset_workbench_layout(studio_app)
    _tag_studio_redraw(context)


def _save_customization_preferences() -> None:
    global _customization_initial_save_pending, _theme_migration_save_pending, _customization_initial_save_attempts
    result = bpy.ops.wm.save_userpref()
    if "FINISHED" not in result:
        raise RuntimeError("Blender could not save customization preferences")
    # An explicit Apply may save before the registration timer. Its successful
    # transaction now owns persistence; a stale timer must never roll it back.
    _customization_initial_save_pending = False
    _theme_migration_save_pending = False
    _customization_initial_save_attempts = 0


_customization_initial_save_pending = False
_theme_migration_save_pending = False
_customization_initial_save_attempts = 0


class _BASThemePreferenceProbe(bpy.types.AddonPreferences):
    """Read saved enum integers without exposing retired choices in any UI."""
    bl_idname = base_name
    ui_theme: bpy.props.IntProperty(default=1)


def _capture_theme_preference() -> tuple[bool, int | None] | None:
    addon = bpy.context.preferences.addons.get(base_name)
    if addon is None:
        return None
    bpy.utils.register_class(_BASThemePreferenceProbe)
    try:
        preferences = addon.preferences
        is_set = preferences.is_property_set("ui_theme")
        return (is_set, preferences.ui_theme if is_set else None)
    finally:
        bpy.utils.unregister_class(_BASThemePreferenceProbe)


def _backup_theme_migration(snapshot: str) -> None:
    """Write a durable local rollback copy before touching saved theme fields."""
    directory = bpy.utils.user_resource("CONFIG", path="InfHeartOS/migrations", create=True)
    if not directory:
        raise RuntimeError("Cannot locate the theme migration backup directory")
    path = Path(directory) / f"theme-v1-{uuid4().hex}.json"
    temporary = path.with_suffix(".tmp")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(snapshot + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_initial_customization_preferences() -> float | None:
    """Bounded retries keep a usable normalized host when persistence fails."""
    global _customization_initial_save_pending, _theme_migration_save_pending, _customization_initial_save_attempts
    if not _customization_initial_save_pending:
        return None
    if bpy.context.preferences.addons.get(base_name) is None:
        _customization_initial_save_pending = False
        _theme_migration_save_pending = False
        _customization_initial_save_attempts = 0
        return None
    try:
        _save_customization_preferences()
    except Exception:
        # The existing saved profile and durable pre-migration backup remain
        # the recovery source. Hosts may already reference this RNA class, so
        # never restore retired enum values or re-register it on a timer error.
        # Keep the valid live theme/draft; a later Apply/Save can persist them.
        _customization_initial_save_attempts += 1
        logger.exception("Could not save initial customization preferences (%d/3); "
                         "normalized preferences remain active and can be saved again",
                         _customization_initial_save_attempts)
        if _customization_initial_save_attempts < 3:
            return 1.0
    return None


def _cancel_initial_customization_save() -> None:
    global _customization_initial_save_pending, _theme_migration_save_pending, _customization_initial_save_attempts
    _customization_initial_save_pending = False
    _theme_migration_save_pending = False
    _customization_initial_save_attempts = 0
    if bpy.app.timers.is_registered(_save_initial_customization_preferences):
        bpy.app.timers.unregister(_save_initial_customization_preferences)


def _initialize_customization_preferences(preferences: "BlenderAIStudioPref", *, existing_user: bool,
                                          theme_identity: tuple[bool, int | str | None] | None = None) -> None:
    # Keep the preferences -> Studio customization import out of module loading
    # while inherited RNA declarations and Studio services initialize each other.
    from ..studio.customization import SCHEMA_VERSION, initialize_preferences
    from ..studio.customization.presence import migrate_to_modes
    from ..studio.customization.theme_migration import ThemeIdentity, migrate_theme_preferences

    needs_save = preferences.customization_schema_version < SCHEMA_VERSION
    migrated = migrate_theme_preferences(
        preferences,
        identity=ThemeIdentity(*theme_identity) if theme_identity is not None else None,
        backup=_backup_theme_migration, restore_identity=_restore_theme_preference_identity,
    )
    # Blender 5.0's operator dispatcher needs context.view_layer, which is
    # unavailable under addon_utils' _RestrictContext during registration.
    # Apply/checkpoint transactions keep their synchronous persistence callback.
    initialize_preferences(preferences, existing_user=existing_user, persist=False)
    # New installs are already Efficient; an upgrade moves there once and can restore.
    migrated = migrate_to_modes(preferences) or migrated
    if needs_save or migrated:
        global _customization_initial_save_pending, _theme_migration_save_pending
        _theme_migration_save_pending = _theme_migration_save_pending or migrated
        _customization_initial_save_pending = True
        if not bpy.app.timers.is_registered(_save_initial_customization_preferences):
            bpy.app.timers.register(_save_initial_customization_preferences, first_interval=0.0)


def _update_customization_feedback(self: "BlenderAIStudioPref", context) -> None:
    # Avoid the preferences -> Studio lifecycle import cycle.
    from ..studio.gui.feedback_policy import configure
    from ..studio.gui.effects_policy import configure as configure_effects, set_placeholder_effect
    from ..studio.core.generation_placeholders import SWITCH

    configure(self)
    configure_effects(self)
    set_placeholder_effect(self.generation_placeholder_effect)
    SWITCH.enabled = bool(self.generation_placeholder)
    SWITCH.splat_gathers = bool(self.generation_placeholder_splat_gather_always)
    SWITCH.progress = str(self.generation_placeholder_progress)
    _tag_studio_redraw(context)


def _update_ui_corner_style(self: "BlenderAIStudioPref", context) -> None:
    theme_manager.set_corner_style(self.ui_corner_style)
    _tag_studio_redraw(context)


def _update_genesis_reasoning_display_style(
    self: "BlenderAIStudioPref", context: bpy.types.Context,
) -> None:
    """Refresh the local presentation without touching model preferences."""
    _tag_studio_redraw(context)


def _update_settings_show_descriptions(
    self: "BlenderAIStudioPref", context: bpy.types.Context,
) -> None:
    _tag_studio_redraw(context)


def _update_activity_island(self: "BlenderAIStudioPref", context) -> None:
    _update_customization_feedback(self, context)


def _update_character_voice_family(self, context) -> None:
    from ..studio.agent.runtime.character_voice_profiles import FAMILIES
    family = self.activity_narration_voice_family
    if family == "AUTO":
        self.activity_narration_voice = "AUTO"
    elif self.activity_narration_voice not in FAMILIES.get(family, ()):
        self.activity_narration_voice = FAMILIES[family][0]
    _tag_studio_redraw(context)


def _update_suggestion_policy(self: "BlenderAIStudioPref", context) -> None:
    """Refresh open Studio surfaces when the suggestion strategy changes."""
    _tag_studio_redraw(context)


def _update_corner_smoothing_scope(
    self: "BlenderAIStudioPref",
    context,
) -> None:
    theme_manager.set_corner_smoothing_scope(self.corner_smoothing_scope)
    _tag_studio_redraw(context)


class BlenderAIStudioPref(
    bpy.types.AddonPreferences,
    OnlineUpdate,
    Privacy,
    Debug,
    BasPlaceToolAddonPreferenceProps,
    BasScatterToolAddonPreferenceProps,
    AgentSecurityPreferences,
    AgentGenerationPreferences,
    AgentProviderPreferences,
):
    bl_idname = base_name
    # Confirmed display values remain RNA properties. The JSON below contains
    # only an unfinished local draft and is never read by rendering/audio.
    customization_schema_version: bpy.props.IntProperty(default=0, options={'HIDDEN'})
    customization_revision: bpy.props.IntProperty(default=0, min=0, options={'HIDDEN'})
    customization_status: bpy.props.EnumProperty(
        items=(("NEW", "New", ""), ("UPGRADE", "Upgrade", ""),
               ("DEFERRED", "Later", ""), ("COMPLETED", "Complete", "")),
        default="NEW", options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    customization_draft: bpy.props.StringProperty(default="", options={'HIDDEN'})
    customization_direction: bpy.props.EnumProperty(
        name="Working preference", items=(("GAME", "Immersive play", ""),
            ("QUIET", "Quiet simplicity", ""), ("CREATE", "Visual creation", ""),
            ("INFORMATION", "Information efficiency", ""), ("CUSTOM", "Custom", "")),
        default="GAME", **translation_context,
    )
    customization_profession: bpy.props.EnumProperty(
        name="Work or main use", description="Local recommendations only; does not change roles, tools or permissions",
        items=(("NONE", "No profession recommendation", ""), ("GAME_3D", "3D / game creation", ""),
            ("DESIGN", "Visual design", ""), ("DEVELOPMENT", "Development / technical", ""),
            ("CONTENT", "Art / content", ""), ("BUSINESS", "Business / collaboration", ""),
            ("LEARNING", "Learning / exploration", "")),
        default="NONE", **translation_context,
    )
    ui_effects_profile: bpy.props.EnumProperty(
        name="Interface effects and resource use",
        description="Decoration budget only; does not change generation quality or task timing",
        items=(("LOW", "Low · Light", "Minimal decoration"),
               ("BALANCED", "Medium · Balanced", "Moderate transitions"),
               ("HIGH", "High · Rich", "Richer bounded visual feedback"),
               ("ULTRA", "Ultra · Full effects", "Complete supported effects with bounded resources")),
        default="BALANCED", update=_update_activity_island, **translation_context,
    )
    ui_reduce_motion: bpy.props.BoolProperty(
        name="Reduce interface motion", description="Show state changes without decorative movement",
        default=False, update=_update_activity_island, **translation_context,
    )
    generation_placeholder: bpy.props.BoolProperty(
        name="Generation placeholder",
        description="While something generates, a box or a board in the scene shows where the result will land",
        default=True, update=_update_activity_island, **translation_context,
    )
    generation_placeholder_effect: bpy.props.EnumProperty(
        name="Placeholder effect",
        description="How a generation's placeholder in the scene shows it is still working",
        items=(("sweep", "Light sweep", "A soft band of light sweeps across"),
               ("holo", "Hologram", "Scan lines climb with a slight flicker"),
               ("gather", "Gathering particles", "Points of light fly in and settle"),
               ("wire", "Growing wireframe", "The outline is drawn as the work goes"),
               ("voxel", "Voxel fill", "Small cubes stack up from the bottom"),
               ("breath", "Breathing glow", "The edges glow softly in and out"),
               ("solid", "Scan plane", "A solid plane moves up and down"),
               ("random", "Random", "Each placeholder picks one of these")),
        default="sweep", update=_update_activity_island, **translation_context,
    )
    generation_placeholder_progress: bpy.props.EnumProperty(
        name="Placeholder shows",
        description="What a generation's placeholder label shows of the work",
        items=(("TIME", "Time", "How long it has run so far"),
               ("PERCENT", "Percent", "An estimate from how long such work usually takes")),
        default="TIME", update=_update_activity_island, **translation_context,
    )
    # A new name, off by default: the earlier switch (on by default, so saved as on) is left behind once, and
    # splats follow the chosen effect like every placeholder.
    generation_placeholder_splat_gather_always: bpy.props.BoolProperty(
        name="Splats always gather",
        description="On: a Gaussian splat's placeholder always shows gathering points of light, whatever the effect",
        default=False, update=_update_activity_island, **translation_context,
    )
    ui_corner_style: bpy.props.EnumProperty(
        name="Corner style", items=(("THEME", "Follow theme", "Preserve the theme's original corner design"),
            ("SQUARE", "Square", "Zero radius for rectangular controls and surfaces"),
            ("ROUND", "Round", "Circular corners without smoothing"),
            ("SOFT", "Smooth", "Continuous rounded corners")),
        default="THEME", update=_update_ui_corner_style, **translation_context,
    )
    genesis_reasoning_display_style: bpy.props.EnumProperty(
        name="Reasoning control style",
        description="Choose how reasoning levels appear in Agent Mode",
        items=(("ENERGY", "Electronic energy bar", "Continuous illuminated track", 0),
               ("LED", "LED level modules", "Separate illuminated modules for each level", 1)),
        default="ENERGY", update=_update_genesis_reasoning_display_style,
        **translation_context,
    )
    # The Studio mode (customization.presence). New installs start Efficient
    # (customization.initialize_preferences) and upgrades move there once
    # (presence.migrate_to_modes), keeping what they had to restore.
    assistant_presence: bpy.props.EnumProperty(
        name="Mode", items=(("FOCUS", "Efficient", "Silent, without commentary, heroes or cards"),
            ("QUIET", "Simple", "Only what the task needs"),
            ("STANDARD", "Standard", "Suggestions and status when useful"),
            ("EXPRESSIVE", "Companion", "Heroes, card hands and live commentary")),
        default="STANDARD", update=_update_activity_island, **translation_context,
    )
    studio_modes_version: bpy.props.IntProperty(default=0, options={'HIDDEN'})
    # What an upgrade had before it moved to Efficient, until restored or dismissed.
    studio_mode_restore: bpy.props.StringProperty(default="", options={'HIDDEN'})
    # A new install's Simple level still has to hide the hero bar and cards,
    # which live in the Agent configuration; the first Studio host writes them.
    presence_surfaces_pending: bpy.props.BoolProperty(default=False, options={'HIDDEN'})
    # New installs are invited once, after their first real result in Simple,
    # to turn on companions. Upgrades are never invited.
    companion_invitation_pending: bpy.props.BoolProperty(default=False, options={'HIDDEN'})
    card_presentation: bpy.props.EnumProperty(
        name="Action presentation", items=(("LIST", "Action list", "Compact actions with the same capabilities"),
            ("CARDS", "Cards", "Illustrated action cards")),
        default="CARDS", update=_update_activity_island, **translation_context,
    )
    feedback_muted: bpy.props.BoolProperty(
        name="Mute automatic feedback", description="Mute interface, task and character feedback; intentional media playback has its own controls",
        default=True, update=_update_customization_feedback, **translation_context,
    )
    feedback_task_sounds_enabled: bpy.props.BoolProperty(
        name="Task feedback sounds", description="Allow automatic completion and waiting sounds",
        default=False, update=_update_customization_feedback, **translation_context,
    )
    master_move_live_suggestions: bpy.props.BoolProperty(
        name="Live AI suggestions",
        description="Master Move asks the analysis model for next steps when the selection settles",
        default=False,
        **translation_context,
    )
    master_move_live_consent: bpy.props.BoolProperty(default=False, options={'HIDDEN'})
    master_move_quick_actions: bpy.props.StringProperty(default="", options={'HIDDEN'})
    # JSON list of generation model names the user starred; first = top of the picker.
    generation_pinned_models: bpy.props.StringProperty(default="", options={'HIDDEN'})
    # JSON list of agent model keys the user starred; first = top of the agent picker.
    agent_pinned_models: bpy.props.StringProperty(default="", options={'HIDDEN'})
    suggestion_policy: bpy.props.EnumProperty(
        name="Suggestion policy",
        description="Choose when InfHeartOS offers actionable next-step suggestions",
        items=(
            ("AUTO", "Automatic", "Show suggestions when the assistant identifies a meaningful next step"),
            ("ALWAYS", "Always show next step", "Always provide at least one safe next step after an assistant reply"),
            ("MANUAL", "On request", "Only provide suggestions after you explicitly request them"),
        ),
        # RNA supplies this only when unset; keep explicitly saved choices.
        default="AUTO",
        update=_update_suggestion_policy,
        **translation_context,
    )
    ui_scale_mode: bpy.props.EnumProperty(
        name="Interface size",
        description="Choose automatic display adaptation or a custom interface size",
        items=(
            ("AUTO", "Automatic fit", "Follow the current Blender window's display scale"),
            ("CUSTOM", "Custom", "Use your preferred interface size"),
        ),
        default="AUTO",
        update=_update_ui_scale_mode,
        **translation_context,
    )
    ui_pre_scale: bpy.props.FloatProperty(
        name="UI Pre Scale Factor",
        default=0.5,
        min=0.3,
        max=2.0,
        update=_update_ui_pre_scale,
        **translation_context,
    )
    ui_scale_percent: bpy.props.IntProperty(
        name="Custom UI size (%)",
        description="Adjust text, icons and controls together",
        default=100,
        min=60,
        max=400,
        get=_get_ui_scale_percent,
        set=_set_ui_scale_percent,
        options={'SKIP_SAVE'},
        **translation_context,
    )
    ui_text_scale_percent: bpy.props.IntProperty(
        name="Interface text size (%)",
        description="Adjust Studio interface text independently of interface size",
        default=100,
        min=100,
        max=200,
        update=_update_ui_scale_mode,
        **translation_context,
    )
    agent_chat_font_percent: bpy.props.IntProperty(
        name="Agent chat text size (%)",
        description="Adjust Agent conversation text independently of interface text",
        default=100,
        min=100,
        max=200,
        update=_update_ui_scale_mode,
        **translation_context,
    )
    studio_left_panel_width: bpy.props.FloatProperty(
        name="Preferred left panel width",
        description="Zero uses the recommended panel width",
        default=0.0,
        min=0.0,
        max=1600.0,
        **translation_context,
    )
    studio_right_panel_width: bpy.props.FloatProperty(
        name="Preferred right panel width",
        description="Zero uses the recommended panel width",
        default=0.0,
        min=0.0,
        max=1600.0,
        **translation_context,
    )
    asset_bench_card_size_percent: bpy.props.IntProperty(
        name="Asset bench card size (%)",
        description="Smaller cards show more assets. Applies to both bench tabs; 100% keeps the default layout.",
        default=100,
        min=50,
        max=180,
        update=_update_asset_bench_card_size,
        **translation_context,
    )
    studio_discovery_panel_places: bpy.props.StringProperty(
        name="Discovery panel places",
        description="Where the automatic part discovery panel was left in each layout",
        default="", options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    studio_master_move_panel_places: bpy.props.StringProperty(
        name="Master Move panel places",
        description="Where the Master Move panel was left in each layout",
        default="", options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    studio_companion_places: bpy.props.StringProperty(
        name="Aurora places",
        description="Where the wallet companion was left in each layout",
        default="", options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    studio_companion_shown: bpy.props.BoolProperty(
        name="Show Aurora in the viewport",
        description="Off, Aurora is tucked into the corner of your avatar in the account bar",
        default=False, options={'HIDDEN'}, **translation_context,
    )
    studio_companion_silent: bpy.props.BoolProperty(
        name="Aurora is hidden",
        description="Hidden, Aurora stays tucked away and does not speak up until she is summoned",
        default=False, options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    studio_companion_scale: bpy.props.IntProperty(
        name="Size",
        description="How tall Aurora stands, in percent of her full size",
        default=80, min=60, max=140, subtype='PERCENTAGE', options={'HIDDEN'}, **translation_context,
    )
    studio_companion_opacity: bpy.props.IntProperty(
        name="Opacity",
        description="How opaque Aurora is while idle; hovering or speaking shows her at 100%",
        default=90, min=30, max=100, subtype='PERCENTAGE', options={'HIDDEN'}, **translation_context,
    )
    studio_companion_brightness: bpy.props.IntProperty(
        name="Brightness",
        description="How bright Aurora is while idle; hovering or speaking shows her at 100%",
        default=90, min=50, max=100, subtype='PERCENTAGE', options={'HIDDEN'}, **translation_context,
    )
    studio_companion_fade: bpy.props.IntProperty(
        name="Bottom fade",
        description="How much of Aurora's bust fades out above her plate; 0% keeps her whole",
        default=0, min=0, max=40, subtype='PERCENTAGE', options={'HIDDEN'}, **translation_context,
    )
    studio_companion_introduced: bpy.props.BoolProperty(
        name="Aurora introduced",
        description="The wallet companion introduced herself the first time she was summoned",
        default=False, options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    wallet_exchange_pack: bpy.props.IntProperty(
        name="Last exchange pack",
        description="The Genesis CP pack exchanged last; the wallet starts on it",
        default=0, min=0, options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    studio_yield_to_sidebar: bpy.props.BoolProperty(
        name="Auto-hide right panels when N sidebar opens",
        description="Temporarily hide the asset bench, navigation rail and account bar while the native sidebar is open",
        default=True,
        **translation_context,
    )
    studio_show_start_page_on_startup: bpy.props.BoolProperty(
        name="Show welcome page on startup",
        description="Show the welcome page the first time Studio opens in each Blender session",
        default=True,
        **translation_context,
    )
    welcome_page_media_source: bpy.props.EnumProperty(
        name="Welcome page media",
        description="Choose the artwork shown on the welcome page",
        items=(
            (
                "BUILT_IN",
                "Built-in",
                "Use the InfHeartOS welcome artwork",
            ),
            (
                "IMAGE",
                "Custom image",
                "Use a local image as the welcome artwork",
            ),
            (
                "VIDEO",
                "Custom video",
                "Use a local video and its generated static thumbnail",
            ),
        ),
        default="BUILT_IN",
        **translation_context,
    )
    welcome_page_image_path: bpy.props.StringProperty(
        name="Welcome page image",
        description="Source path for a custom welcome page image",
        subtype="FILE_PATH",
        default="",
        **translation_context,
    )
    welcome_page_video_path: bpy.props.StringProperty(
        name="Welcome page video",
        description="Source path for a custom welcome page video",
        subtype="FILE_PATH",
        default="",
        **translation_context,
    )
    welcome_page_thumbnail_path: bpy.props.StringProperty(
        name="Welcome page thumbnail",
        description="Static thumbnail generated from a custom welcome page video",
        subtype="FILE_PATH",
        default="",
        **translation_context,
    )
    welcome_page_thumbnail_time: bpy.props.FloatProperty(
        name="Welcome page thumbnail time",
        description="Video position in seconds used when generating the static thumbnail",
        default=1.0,
        min=0.0,
        max=3600.0,
        **translation_context,
    )
    studio_panel_margin_top: bpy.props.FloatProperty(
        name="Preferred panel top margin",
        default=20.0,
        min=0.0,
        **translation_context,
    )
    studio_panel_margin_bottom: bpy.props.FloatProperty(
        name="Preferred panel bottom margin",
        default=20.0,
        min=0.0,
        **translation_context,
    )
    settings_density: bpy.props.EnumProperty(
        name="Settings Density",
        description="Choose how much information is visible in the settings center",
        items=(
            ("COMPACT", "Compact", "Show more settings without reducing primary text size", 0),
            ("COMFORTABLE", "Comfortable", "Use larger cards and wider spacing", 1),
            ("STANDARD", "Standard", "Balanced spacing without reducing text size", 2),
        ),
        default="COMPACT",
        **translation_context,
    )
    settings_show_descriptions: bpy.props.BoolProperty(
        name="Detailed Mode",
        description="Show detailed explanations in the settings center",
        default=True,
        update=_update_settings_show_descriptions,
        **translation_context,
    )
    activity_island_size: bpy.props.EnumProperty(
        name="Activity island size",
        description="Choose the text and control size of the activity island",
        items=(
            ("STANDARD", "Standard", "Readable text with a compact footprint"),
            ("COMFORTABLE", "Comfortable", "Larger text and more generous controls"),
            ("LARGE", "Large text", "Extra-large text and controls"),
        ),
        default="STANDARD",
        update=_update_activity_island,
        **translation_context,
    )
    agent_scene_marks: bpy.props.BoolProperty(
        name="Show where the Agent works",
        description=("Briefly frame what the Agent looks at and mark the objects it reads or edits. "
                     "Computer control always stays visible"),
        default=True,
        update=_update_activity_island,
        **translation_context,
    )
    activity_island_reduce_motion: bpy.props.BoolProperty(
        name="Reduce activity island motion",
        description="Show activity changes immediately without movement or continuous effects",
        default=False,
        update=_update_activity_island,
        **translation_context,
    )
    activity_narration_mode: bpy.props.EnumProperty(
        name="Narration mode",
        description="Choose how Agent progress is presented in the viewport",
        items=(
            ("OFF", "Off", "Do not show Agent narration"),
            ("STATUS", "Status bar", "Show only a compact current-stage indicator"),
            ("DIALOG", "Dialogue", "Show a character commentary bubble that collapses automatically when playback ends"),
            ("IMMERSIVE", "Immersive", "Use the dialogue card with stronger stage emphasis"),
        ),
        default="STATUS",
        update=_update_activity_island,
        **translation_context,
    )
    activity_narration_frequency: bpy.props.EnumProperty(
        name="Narration frequency",
        description="Limit how often Agent progress is narrated",
        items=(
            ("OFF", "Off", "Never narrate progress"),
            ("KEY", "Key moments", "Narrate start, waiting, completion and failure"),
            ("STANDARD", "Standard", "Narrate each major stage once"),
            ("DETAILED", "Detailed", "Include important sub-step changes"),
        ),
        default="KEY",
        update=_update_activity_island,
        **translation_context,
    )
    activity_celebration: bpy.props.EnumProperty(
        name="Completion celebration",
        description="Choose the visual feedback shown after a real successful result",
        items=(
            ("OFF", "Off", "Do not show completion effects"),
            ("LIGHT", "Light", "Use a short neon highlight"),
            ("STANDARD", "Standard", "Use a highlight and a brief spark effect"),
            ("MILESTONE", "Milestone", "Use the strongest non-blocking completion treatment"),
        ),
        default="LIGHT",
        update=_update_activity_island,
        **translation_context,
    )
    activity_narration_tone: bpy.props.EnumProperty(
        name="Commentary tone",
        description="Choose the narrator's style independently of frequency",
        items=(("PROFESSIONAL", "Professional", "Concise, factual live commentary"),
               ("LIVELY", "Lively", "Friendly commentary with a sense of occasion"),
               ("ENERGETIC", "Energetic", "Emphasize real turning points and completed work")),
        default="LIVELY", update=_update_activity_island, **translation_context,
    )
    activity_narration_position: bpy.props.FloatVectorProperty(
        name="Commentary position", size=2, default=(-1.0, -1.0), min=-1.0, max=1.0,
        options={'HIDDEN'}, update=_update_activity_island,
        translation_context=PROP_TCTX,
    )
    activity_narration_sound_mode: bpy.props.EnumProperty(
        name="Character speech",
        description="Local character syllables accompany commentary; subtitles carry the meaning",
        items=(("OFF", "Off", "Silent commentary"),
               ("SHORT", "Short phrases", "A brief character voice at the start of each spoken line"),
               ("FULL", "Full phrases", "Reveal the subtitle along with the character voice")),
        default="OFF", update=_update_activity_island, **translation_context,
    )
    activity_narration_voice: bpy.props.EnumProperty(
        name="Character voice",
        description="Use a stable voice for each role or choose a shared voice family",
        items=(("AUTO", "Follow role", "Each role keeps its own stable voice"),
               ("SOFT", "Soft voice", "Warm and gentle syllables"),
               ("LIVELY", "Lively voice", "Bright and playful syllables"),
               ("ELECTRONIC", "Electronic sprite", "Synthetic syllables with a digital character"),
               ("MALE", "Male voice", "Warm lower resonance"),
               ("FEMALE", "Female voice", "Clear bright resonance"),
               ("NEUTRAL", "Neutral voice", "Balanced character resonance"),
               ("XYLOPHONE", "Wooden xylophone", "Short wooden notes in phrases"),
               ("PLUCKED", "Soft plucked strings", "Gentle plucked phrases")),
        default="AUTO", update=_update_activity_island, **translation_context,
    )
    activity_narration_voice_family: bpy.props.EnumProperty(
        name="Voice type", items=(("AUTO", "Follow role", "Use each role's saved voice"),
            ("CHARACTER", "Character voices", "Male, female and neutral character voices"),
            ("INSTRUMENT", "Instrument voices", "Musical phrases accompany subtitles"),
            ("FANTASY", "Fantasy voices", "Playful synthetic character voices")),
        default="AUTO", update=_update_character_voice_family, **translation_context,
    )
    activity_narration_softness: bpy.props.FloatProperty(
        name="Voice softness", description="Soften sharpness and dense attacks without only lowering volume",
        default=.5, min=0.0, max=1.0, update=_update_activity_island, **translation_context,
    )
    activity_narration_role_voices: bpy.props.StringProperty(
        name="Role voice bindings", default="{}", options={'HIDDEN'}, update=_update_activity_island,
        translation_context=PROP_TCTX,
    )
    activity_narration_preview_scene: bpy.props.EnumProperty(
        name="Voice preview scene", items=(("NORMAL", "Commentary", "Hear an ordinary line"),
            ("QUESTION", "Question", "Hear a questioning line"),
            ("COMPLETE", "Completion", "Hear an excited completion line")),
        default="NORMAL", update=_update_activity_island, **translation_context,
    )
    activity_narration_completion_duration: bpy.props.EnumProperty(
        name="Completion display", description="Keep the result readable after speech ends",
        items=(("5", "5 seconds", "At least five seconds and a reading pause"),
               ("8", "8 seconds", "At least eight seconds and a reading pause"),
               ("12", "12 seconds", "At least twelve seconds and a reading pause"),
               ("MANUAL", "Close manually", "Keep the result until you close it")),
        default="8", update=_update_activity_island, **translation_context,
    )
    activity_narration_completion_sound: bpy.props.BoolProperty(
        name="Completion sound", description="Play one short tone after a successful result, independently of narration",
        default=False, update=_update_activity_island, **translation_context,
    )
    activity_narration_completion_volume: bpy.props.FloatProperty(
        name="Completion volume", default=.2, min=0.0, max=1.0,
        update=_update_activity_island, **translation_context,
    )
    activity_narration_volume: bpy.props.FloatProperty(
        name="Commentary volume", description="Character speech volume; automatically lowered while media plays",
        default=0.25, min=0.0, max=1.0, update=_update_activity_island, **translation_context,
    )
    activity_narration_sound_frequency: bpy.props.EnumProperty(
        name="Voice frequency", description="Choose how often the character speaks independently of subtitle frequency",
        items=(("KEY", "Key moments", "Voice only at the start, decisions, errors and completion"),
               ("STANDARD", "Standard", "Voice at key moments and spaced action changes"),
               ("ALL", "Every line", "Voice accompanies each new commentary line")),
        default="STANDARD", update=_update_activity_island, **translation_context,
    )
    corner_smoothing: bpy.props.IntProperty(
        name="Corner Smoothing",
        description=(
            "0-100. 0 keeps circular corners; 45-75 is recommended; "
            "higher values increase the continuous-corner radius."
        ),
        default=45,
        min=0,
        max=100,
        update=_update_corner_smoothing,
        **translation_context,
    )
    corner_radius_scale: bpy.props.FloatProperty(
        name="Global Corner Radius",
        description="Scale Studio control, card, panel, and window corner radii",
        default=1.0,
        min=0.5,
        max=2.0,
        precision=2,
        update=_update_corner_radius_scale,
        **translation_context,
    )
    corner_smoothing_scope: bpy.props.EnumProperty(
        name="Corner Smoothing Scope",
        description="Choose which Studio-drawn surfaces use continuous corners",
        items=(
            (
                "CONTROLS",
                "Common controls",
                "Buttons, inputs, sliders, dropdowns, and shared cards",
            ),
            (
                "SURFACES",
                "Studio surfaces",
                "Common controls plus connected Studio panels and slot surfaces",
            ),
        ),
        default="CONTROLS",
        update=_update_corner_smoothing_scope,
        **translation_context,
    )
    video_hover_preview_scale: bpy.props.FloatProperty(
        name="Video Hover Preview Scale",
        description="Scale factor for video hover playback preview width",
        default=1.0,
        min=0.1,
        max=10.0,
        **translation_context,
    )
    video_hover_preview_fixed_width: bpy.props.IntProperty(
        name="Video Hover Preview Fixed Width",
        description="Base width in pixels for video hover playback preview",
        default=1080,
        min=64,
        max=8192,
        **translation_context,
    )
    reference_thumbnail_display_mode: bpy.props.EnumProperty(
        name="Media Thumbnail Display Mode",
        description="How reference assets and history video thumbnails are fitted inside their cells",
        items=(
            ("FIT", "Fit", "Show the complete image while preserving its aspect ratio"),
            ("FILL", "Fill", "Fill the thumbnail and crop overflow while preserving aspect ratio"),
            ("STRETCH", "Stretch", "Stretch the image to fill the thumbnail"),
        ),
        default="FILL",
        **translation_context,
    )
    reference_asset_cell_size: bpy.props.IntProperty(
        name="Reference Asset Size",
        description="Thumbnail size for image, video, and model references",
        # Captions need ASSET_LABEL_MIN_SIZE (70); the default also matches the
        # 88 px tool tiles below every reference grid (REFERENCE_CELL_SIZE_DEFAULT).
        default=88,
        min=60,
        max=200,
        **translation_context,
    )
    show_reference_asset_names: bpy.props.BoolProperty(
        name="Show Reference Asset Names",
        description="Show names on image, video, and model reference thumbnails",
        default=True,
        **translation_context,
    )
    def update_ui_theme(self, context):
        theme_manager.set_theme(self.ui_theme)
        # Theme colors are resolved during drawing; request a redraw so every
        # open Studio viewport (including the floating command/status bars)
        # reflects the new palette immediately.
        _tag_studio_redraw(context)

    ui_theme: bpy.props.EnumProperty(
        name="UI Theme",
        description="Select InfHeartOS panel theme",
        items=theme_manager.preference_items,
        default="tripo",
        update=update_ui_theme,
        **translation_context,
    )
    ui_theme_migration_version: bpy.props.IntProperty(default=0, options={'HIDDEN'})
    ui_theme_migration_backup: bpy.props.StringProperty(default="", options={'HIDDEN'})

    show_theme_editor: bpy.props.BoolProperty(
        name="Show Theme Editor",
        description="Show the live theme editor panel in the InfHeartOS viewport",
        default=False,
        **translation_context,
    )

    show_component_style_gallery: bpy.props.BoolProperty(
        name="Show Component Style Gallery",
        description="Show the InfHeartOS component style gallery in the viewport",
        default=False,
        **translation_context,
    )

    use_bpy_image_load: bpy.props.BoolProperty(
        name="Use Blender Image Load",
        description="Use Blender's image loader to load images",
        default=False,
        **translation_context,
    )

    history_reopen_after_scene_drop: bpy.props.BoolProperty(
        name="Return to history after scene drop",
        description="Applies to drag-and-drop interactions in Generation History. When off, the floating window stays collapsed after assets are dropped into the scene; canceling the drag still restores it.",
        default=False,
        **translation_context,
    )
    online_history_page_size: bpy.props.IntProperty(
        name="Generation History Page Size",
        default=20,
        min=20,
        max=50,
        options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    online_history_source: bpy.props.StringProperty(
        name="Generation History Source",
        default="LOCAL",
        options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    online_history_state: bpy.props.StringProperty(
        name="Generation History State",
        default="SUCCESS",
        options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    online_history_gen_type: bpy.props.StringProperty(
        name="Generation History Type",
        default="",
        options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    online_history_preview_size: bpy.props.FloatProperty(
        name="Generation History Preview Size",
        default=220.0,
        min=140.0,
        max=360.0,
        options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    online_history_window_layout: bpy.props.StringProperty(
        name="Generation History Window Layout",
        default="",
        options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    asset_large_import_warning: bpy.props.BoolProperty(
        name="Large file import warning", default=True, options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    model_preview_quality: bpy.props.EnumProperty(
        name="Preview quality", default="medium", options={'HIDDEN'},
        items=(("low", "Low", ""), ("medium", "Medium", ""), ("high", "High", ""), ("ultra", "Ultra", "")),
        translation_context=DEFAULT_TCTX,
    )
    model_preview_dynamic_resolution: bpy.props.BoolProperty(
        name="Smooth mode", default=True, options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )
    asset_browser_state: bpy.props.StringProperty(
        name="Asset Browser State", default="", options={'HIDDEN'},
        translation_context=PROP_TCTX,
    )

    def update_cache_dir(self, context):
        self.output_cache_dir_not_writable = not check_folder_writable_permission(self.output_cache_dir)
        # The history media root is derived from this setting.  Resolve the
        # relocation on the main thread, then repair live item paths so the
        # open Asset Workshop and Generation History cards keep working.
        try:
            # Delayed imports avoid the preferences -> studio registration
            # cycle during add-on startup.
            from ..studio.clients.history import StudioHistory
            from ..studio.clients.history.media import (
                consume_history_root_migration,
                history_media_root,
            )

            history_media_root()
            migration = consume_history_root_migration()
            if migration is not None:
                StudioHistory.get_instance().rewrite_output_paths(*migration)
        except (AttributeError, ImportError, OSError, ReferenceError, RuntimeError, TypeError, ValueError):
            logger.debug("Unable to relocate generation history output files")

    output_cache_dir_not_writable: bpy.props.BoolProperty(default=False)
    output_cache_dir: bpy.props.StringProperty(
        name="Output Cache Directory",
        subtype="DIR_PATH",
        default=tempfile.gettempdir(),
        update=update_cache_dir,
        **translation_context,
    )
    proxy_enabled: bpy.props.BoolProperty(
        name="Enable Proxy",
        description="Use proxy for InfHeartOS network requests",
        default=False,
        update=_update_proxy_settings,
        **translation_context,
    )
    proxy_url: bpy.props.StringProperty(
        name="Proxy URL",
        description="HTTP or HTTPS proxy URL, for example http://127.0.0.1:7890",
        default=DEFAULT_PROXY_URL,
        update=_update_proxy_settings,
        **translation_context,
    )
    webhook_enabled: bpy.props.BoolProperty(
        name="Enable Message Webhook",
        description="Forward notifications to an external messaging service",
        default=False,
        update=_update_webhook_settings,
        **translation_context,
    )
    webhook_provider: bpy.props.EnumProperty(
        name="Webhook Provider",
        description="Messaging service that receives notifications",
        items=WEBHOOK_PROVIDER_ITEMS,
        default=DEFAULT_PROVIDER,
        update=_update_webhook_settings,
        **translation_context,
    )
    webhook_url: bpy.props.StringProperty(
        name="Webhook URL",
        description="HTTPS endpoint of the messaging service webhook",
        subtype="PASSWORD",
        default="",
        update=_update_webhook_settings,
        **translation_context,
    )
    webhook_secret: bpy.props.StringProperty(
        name="Webhook Signing Secret / Token",
        description=(
            "Optional signing secret, or bearer token for Generic JSON"
        ),
        subtype="PASSWORD",
        default="",
        update=_update_webhook_settings,
        **translation_context,
    )
    # Blender's own language setting, so it never drifts from Blender's Preferences.
    interface_language: bpy.props.EnumProperty(
        name="Interface Language",
        description="Language of the add-on and Blender's interface",
        items=_INTERFACE_LANGUAGE_ITEMS,
        get=_get_interface_language,
        set=_set_interface_language,
        **translation_context,
    )
    page_type: bpy.props.EnumProperty(
        name="Page Type",
        items=[
            ("SETTING", "Settings", ""),
            ("AGENT", "Agent Mode", ""),
            ("UI", "UI", ""),
            ("SAFETY", "Safety", "Agent permission defaults and audit history"),
            ("DEV", "Dev Environment", ""),
            ("PRIVACY", "Privacy", ""),
            ("ONLINE_UPDATE", "Update Add-on", ""),
        ],
        **translation_context,
    )
    disable_system_prompt: bpy.props.BoolProperty(
        name="Disable System Prompt",
        description="""Some users may have trouble generating images with system prompts enabled.
Disabling system prompts may improve the success rate.
ReRender and Smart Fix will be unavailable in image editing when system prompts are disabled.

You will also need to specify reference images manually.
For example: Move the person from image 1 into image 2.
In edit mode, images are ordered as follows: the main image (current image), the mask image (if any), then the reference images.""",
        default=True,
        **translation_context,
    )

    line_art_prompt: bpy.props.StringProperty(
        name="Line Art Prompt",
        default="保持图像，不要裁剪图像，提取线稿、深度图、法线图和色稿、以四宫格方式铺满画布",
        **translation_context,
    )

    is_draw_image: bpy.props.BoolProperty(
        name="Show asset names and information",
        description="Show names and media information above images and videos in the 3D viewport",
        default=True,
        **translation_context,
    )

    show_board_navigation: bpy.props.BoolProperty(
        name="Show Board Navigation",
        description="Show navigation minimap gizmo in board mode",
        default=True,
        **translation_context,
    )

    show_world_env_panel: bpy.props.BoolProperty(
        name="Show World Environment Panel",
        description="Show ImGui world environment node group properties panel in 3D View",
        default=False,
        **translation_context,
    )
    # Comma-separated ClearConfirm keys whose "Don't ask again" was ticked.
    skipped_clear_confirmations: bpy.props.StringProperty(
        name="Skipped Clear Confirmations",
        description="Clear actions that no longer ask for confirmation",
        default="",
        **translation_context,
    )

    show_tool_bar: bpy.props.BoolProperty(
        name="Show Layer Tools",
        description="Show the floating layer and alignment tools in the 3D View",
        default=False,
        update=_update_layer_tools_visibility,
        **translation_context,
    )
    scene_toolbar_gap_px: bpy.props.FloatProperty(
        name="Toolbar spacing",
        description="Distance from the selection in pixels",
        default=48.0,
        min=12.0,
        max=240.0,
        precision=0,
        update=_update_scene_toolbar_gap,
        **translation_context,
    )
    # The selection toolbar's collapse and where it was dropped (fractions of the view's safe area; -1: it
    # follows the selection), kept across restarts by component/tool_bar.py.
    scene_toolbar_collapsed: bpy.props.BoolProperty(
        name="Toolbar collapsed",
        default=False,
        options={'HIDDEN'},
        **translation_context,
    )
    scene_toolbar_place: bpy.props.FloatVectorProperty(
        name="Toolbar place",
        size=2,
        default=(-1.0, -1.0),
        min=-1.0,
        max=1.0,
        options={'HIDDEN'},
        **translation_context,
    )
    scene_rail_gap_px: bpy.props.FloatProperty(
        name="Control spacing",
        description="Distance between the selected object and its controls in pixels",
        default=24.0,
        min=12.0,
        max=240.0,
        precision=0,
        update=_update_scene_toolbar_gap,
        **translation_context,
    )

    role_alias: bpy.props.StringProperty(
        name="Role Alias",
        description=(
            "Optional display name for Agent loadout presets; leave blank to use "
            "the localized default Role"
        ),
        default="",
        maxlen=32,
        **translation_context,
    )

    agent_append_behavior: bpy.props.EnumProperty(
        name="Default Append Behavior",
        description="Choose how new messages are delivered while Agent is running",
        items=_APPEND_BEHAVIOR_ITEMS,
        default="followup",
        **translation_context,
    )

    auto_open_subagent_windows: bpy.props.BoolProperty(
        name="Open Subagent Windows Automatically",
        description="Open a conversation window whenever the agent dispatches a new subagent",
        default=False,
        **translation_context,
    )

    max_tool_rounds: bpy.props.IntProperty(
        name="Max Tool Rounds Per Turn",
        description="Maximum number of tool-calling rounds allowed in a single agent turn",
        default=32,
        min=1,
        max=256,
        **translation_context,
    )

    agent_max_retries: bpy.props.IntProperty(
        name="Maximum Request Retries per Turn",
        description=(
            "How many times a failed model request is retried automatically before the task pauses "
            "and keeps retrying; 0 disables automatic retries"
        ),
        default=8,
        min=0,
        max=10,
        **translation_context,
    )

    agent_task_token_limit: bpy.props.IntProperty(
        name="Task Token Limit (Thousands)",
        description=(
            "Pause an Agent task once it has used this many thousand model tokens since your last message, "
            "its helpers, retries and automatic continuations included; 0 means no limit. A token limit is "
            "not a spending limit: what a token costs depends on the model"
        ),
        default=0,
        min=0,
        max=100000,
        **translation_context,
    )

    enable_builtin_mcp_server: bpy.props.BoolProperty(
        name="Enable Built-in MCP Server",
        description=(
            "Expose generation and Blender scene tools on authenticated localhost Streamable HTTP"
        ),
        default=True,
        update=_update_builtin_mcp_enabled,
        **translation_context,
    )

    builtin_mcp_port: bpy.props.IntProperty(
        name="Built-in MCP Port",
        description=(
            "Preferred localhost port; up to ten following ports are tried if busy"
        ),
        default=55452,
        min=1024,
        max=65535,
        update=_update_builtin_mcp_port,
        **translation_context,
    )

    # prompt_reverse_prompt: bpy.props.StringProperty(
    #     name="Prompt Reverse Prompt",
    #     default="",
    #     **translation_context,
    # )

    # ---- Sound Effects ----

    def _update_sound_enabled(self, context: bpy.types.Context) -> None:
        if legacy_preferences_restoring():
            # Registration configures audio after every saved value is restored.
            return
        manager = SoundManager.get_instance()
        feedback_updated = False
        if self.sound_enabled:
            if self.sound_theme == "none":
                self.sound_theme = DEFAULT_SOUND_THEME
            # Validate an already selected pack too. Its files may have been
            # removed since selection; failed loading must keep feedback quiet.
            if self.sound_enabled and not manager.load_theme(self.sound_theme):
                self.sound_enabled = False
                return
            if self.sound_enabled and self.feedback_muted:
                # Enabling interface sounds is an explicit request for
                # feedback.  The first-install silent defaults must not make
                # this switch appear ineffective.
                self.feedback_muted = False
                feedback_updated = True
        if not feedback_updated:
            _update_customization_feedback(self, context)
        manager.set_enabled(self.sound_enabled)

    def _update_sound_theme(self, context: bpy.types.Context) -> None:
        if legacy_preferences_restoring():
            return
        manager = SoundManager.get_instance()
        loaded = manager.load_theme(self.sound_theme)
        if not loaded:
            # "none" is an explicit mute choice.  A broken pack must not
            # leave the UI reporting enabled sound with no playable assets.
            if self.sound_enabled:
                self.sound_enabled = False
            else:
                # Task sounds and explicit previews can still have a live or
                # pending handle when interface sounds are already disabled.
                manager.set_enabled(False)
        bpy.context.preferences.use_preferences_save = True

    def _update_sound_volume(self, context):
        SoundManager.get_instance().set_volume(self.sound_volume)
        bpy.context.preferences.use_preferences_save = True

    sound_enabled: bpy.props.BoolProperty(
        name="Enable Sound Effects",
        description="Enable UI button sound effects",
        default=True,
        update=_update_sound_enabled,
        **translation_context,
    )

    def _get_sound_theme_items(self, context):
        return get_sound_theme_items()

    sound_theme: bpy.props.EnumProperty(
        name="Sound Theme",
        description="Select sound effect theme",
        items=_get_sound_theme_items,
        update=_update_sound_theme,
        **translation_context,
    )

    sound_volume: bpy.props.FloatProperty(
        name="Sound Volume",
        description="Sound effect volume",
        default=1.0,
        min=0.0,
        max=5.0,
        step=1,
        update=_update_sound_volume,
        **translation_context,
    )

    def draw(self, context):
        layout = self.layout
        column = layout.column()
        column.row(align=True).prop(self, "page_type", expand=True)
        if draw_func := getattr(self, f"draw_{self.page_type.lower()}", None):
            draw_func(column.box())

    def draw_setting(self, layout: bpy.types.UILayout):
        support_box = layout.box()
        support_box.label(text=iface("Support"), icon=ui_icon("HELP"))
        support_box.operator("bas.upload_error_report", icon=ui_icon("URL"))

        box = layout.box()
        box.label(text=iface("Experimental"), icon=ui_icon("EXPERIMENTAL"))
        box.prop(self, "enable_experimental_features")
        box.label(text="Get early access to new tool features (which may be unstable). Restart Blender after enabling.")

        storage_box = layout.box()
        storage_box.label(text=iface("Storage"), icon=ui_icon("FILE_FOLDER"))
        column = storage_box.column(align=True)
        not_writable = self.output_cache_dir_not_writable
        _draw_storage_path_row(column, iface("Output Cache Directory", PROP_TCTX), str(self.output_cache_dir),
                               BAS_OT_choose_output_cache_dir.bl_idname, alert=not_writable)
        if not_writable:
            column.alert = True
            column.label(text="Output Cache Directory Not Writable", icon=ui_icon("ERROR"))
            column.label(text="Please change the output cache directory to a writable directory")
        library_column = storage_box.column(align=True)
        _draw_storage_path_row(library_column, _T("Asset library path"),
                               str(AssetLibraryService.get_instance().store.root),
                               BAS_OT_change_asset_library_path.bl_idname)
        if AssetLibraryService.root_controlled_by_environment():
            library_column.label(text=_T("Asset library path is controlled by the environment"), icon=ui_icon("INFO"))
        job = AssetLibraryService.move_job
        if job is not None and job.running:
            fraction = job.progress.fraction
            library_column.progress(
                factor=fraction if fraction is not None else 1.0, type="BAR",
                text=_T(MOVE_PHASE_LABELS[job.progress.phase]),
            )
        other_column = storage_box.column(align=True)
        for label, path in _fixed_storage_paths(str(self.output_cache_dir)):
            _draw_storage_path_row(other_column, _T(label), path)

        box = layout.box()
        box.label(text="Network", icon=ui_icon("WORLD"))
        box.prop(self, "proxy_enabled")
        proxy_column = box.column()
        proxy_column.active = self.proxy_enabled
        proxy_row = proxy_column.row(align=True)
        proxy_row.prop(self, "proxy_url")
        proxy_row.operator("bas.test_network_proxy", text="", icon=ui_icon("PLAY"))
        box.separator()
        box.label(text=iface("Message Webhook"))
        box.prop(self, "webhook_enabled")
        webhook_column = box.column()
        webhook_column.active = self.webhook_enabled
        webhook_column.prop(self, "webhook_provider")
        webhook_column.prop(self, "webhook_url")
        webhook_column.prop(self, "webhook_secret")

        self.draw_service(layout.box())

        layout.separator()
        self.draw_scatter_tool(layout)

    def draw_ui(self, layout: bpy.types.UILayout):
        appearance_box = layout.box()
        appearance_box.label(text=iface("Appearance"), icon=ui_icon("BRUSH_DATA"))
        appearance = appearance_box.column(align=True)
        appearance.use_property_split = True
        appearance.use_property_decorate = False
        appearance.prop(self, "interface_language")
        appearance.prop(self, "ui_scale_mode")
        if self.ui_scale_mode == "CUSTOM":
            appearance.prop(self, "ui_scale_percent")
        appearance.prop(self, "ui_text_scale_percent")
        appearance.prop(self, "agent_chat_font_percent")
        appearance.operator(
            "bas.reset_studio_display_layout",
            text=_T("Restore recommended layout"),
            icon=ui_icon("FILE_REFRESH"),
        )
        appearance.prop(self, "settings_density")
        appearance.prop(self, "studio_yield_to_sidebar")
        appearance.prop(self, "studio_show_start_page_on_startup")
        appearance.prop(self, "activity_island_size")
        appearance.prop(self, "activity_island_reduce_motion")
        appearance.prop(self, "activity_narration_mode")
        appearance.prop(self, "activity_narration_frequency")
        appearance.prop(self, "activity_narration_tone")
        appearance.prop(self, "activity_celebration")
        appearance.prop(self, "activity_narration_sound_mode")
        appearance.prop(self, "activity_narration_voice_family")
        appearance.prop(self, "activity_narration_voice")
        appearance.prop(self, "activity_narration_sound_frequency")
        appearance.prop(self, "activity_narration_softness")
        appearance.prop(self, "activity_narration_completion_duration")
        appearance.prop(self, "activity_narration_completion_sound")
        appearance.prop(self, "activity_narration_completion_volume")
        appearance.prop(self, "activity_narration_volume")
        appearance.prop(self, "corner_smoothing")
        appearance.prop(self, "corner_radius_scale")
        appearance.prop(self, "corner_smoothing_scope")
        appearance.prop(self, "ui_theme")
        appearance.prop(self, "show_theme_editor")
        appearance.prop(self, "show_component_style_gallery")

        suggestions_box = layout.box()
        suggestions_box.label(text=iface("Suggestions"), icon=ui_icon("LIGHT"))
        suggestions = suggestions_box.column(align=True)
        suggestions.use_property_split = True
        suggestions.use_property_decorate = False
        suggestions.prop(self, "suggestion_policy")

        drag_drop_box = layout.box()
        drag_drop_box.label(text=iface("Drag and drop"), icon=ui_icon("MOUSE_MOVE"))
        drag_drop = drag_drop_box.column(align=True)
        drag_drop.use_property_split = True
        drag_drop.use_property_decorate = False
        drag_drop.prop(self, "history_reopen_after_scene_drop")

        viewport_box = layout.box()
        viewport_box.label(text=iface("Viewport Interface"), icon=ui_icon("WINDOW"))
        viewport = viewport_box.column(align=True)
        viewport.use_property_split = True
        viewport.use_property_decorate = False
        viewport.prop(self, "show_world_env_panel")
        viewport.prop(self, "is_draw_image")
        viewport.prop(self, "show_board_navigation")
        viewport.prop(self, "show_tool_bar")
        toolbar_spacing = viewport.row()
        toolbar_spacing.enabled = self.show_tool_bar
        toolbar_spacing.prop(self, "scene_toolbar_gap_px")
        viewport.prop(self, "scene_rail_gap_px")
        restore_row = viewport.row()
        restore_row.enabled = bool(self.skipped_clear_confirmations.strip())
        restore_row.operator(
            "bas.restore_clear_confirmations",
            text=_T("Restore clear confirmations"),
            icon=ui_icon("FILE_REFRESH"),
        )

        reference_box = layout.box()
        reference_box.label(text=iface("Reference Assets"), icon=ui_icon("IMAGE_DATA"))
        reference = reference_box.column(align=True)
        reference.use_property_split = True
        reference.use_property_decorate = False
        reference.prop(self, "use_bpy_image_load")
        reference.prop(self, "reference_thumbnail_display_mode")
        reference.prop(self, "reference_asset_cell_size")
        reference.prop(self, "show_reference_asset_names")

        video_box = layout.box()
        video_box.label(text=iface("Video Hover Preview"), icon=ui_icon("PLAY"))
        video = video_box.column(align=True)
        video.use_property_split = True
        video.use_property_decorate = False
        video.prop(self, "video_hover_preview_scale")
        video.prop(self, "video_hover_preview_fixed_width")

        # Sound Effects
        box = layout.box()
        box.label(text="Sound Effects", icon=ui_icon("SPEAKER"))
        box.prop(self, "sound_enabled")
        col = box.column()
        col.enabled = self.sound_enabled
        col.prop(self, "sound_theme")
        col.prop(self, "sound_volume", slider=True)

    def draw_agent(self, layout: bpy.types.UILayout):
        generation_box = layout.box()
        generation_box.label(text=iface("Generation"), icon=ui_icon("SETTINGS"))
        generation_box.prop(self, "disable_system_prompt")
        generation_box.prop(self, "line_art_model")
        generation_box.prop(self, "line_art_channel")
        generation_box.prop(self, "line_art_prompt")
        generation_box.prop(self, "inherit_params_on_model_switch")

        layout.prop(self, "role_alias")
        layout.prop(self, "agent_append_behavior")
        layout.prop(self, "auto_open_subagent_windows")
        layout.prop(self, "max_tool_rounds")
        layout.prop(self, "agent_max_retries")
        layout.prop(self, "agent_task_token_limit")

        self.draw_generation_routing(layout)

        draw_agent_provider_settings(layout, self)

        cu_box = layout.box()
        cu_box.label(text=iface("Computer Use"), icon=ui_icon("DESKTOP", "WINDOW"))
        cu_box.prop(self, "agent_package_source")
        install_snapshot = CuaDriverInstaller.get_instance().snapshot()
        installed, cua_version = cua_driver_status()
        cu_row = cu_box.row(align=True)
        if installed:
            if cua_version:
                cu_text = iface("cua-driver: %s") % cua_version
            else:
                cu_text = iface("cua-driver: installed (unknown version)")
            cu_row.label(text=cu_text, icon=ui_icon("CHECKMARK"))
        elif install_snapshot.installing:
            cu_row.label(
                text=format_message(install_snapshot.message, _T),
                icon=ui_icon("SORTTIME"),
            )
            cancel_row = cu_row.row(align=True)
            cancel_row.enabled = not install_snapshot.cancel_requested
            cancel_row.operator(
                "bas.cancel_cua_driver_install",
                text=iface("Cancel", msgctxt=OPS_TCTX),
                icon=ui_icon("CANCEL"),
            )
        else:
            cu_row.label(
                text=iface("cua-driver: not installed"),
                icon=ui_icon("BLANK1"),
            )
            cu_row.operator(
                "bas.install_cua_driver",
                text=iface("Install", PROP_TCTX),
                icon=ui_icon("IMPORT"),
            )
        if install_snapshot.installing:
            progress_text = format_message(install_snapshot.message, _T)
            if install_snapshot.total > 0:
                progress_text += (
                    f" {install_snapshot.received / 1_000_000:.1f}"
                    f" / {install_snapshot.total / 1_000_000:.1f} MB"
                )
            else:
                progress_text += f" {install_snapshot.fraction:.0%}"
            cu_box.progress(
                factor=install_snapshot.fraction,
                type="BAR",
                text=progress_text,
            )
            if install_snapshot.logs:
                log_box = cu_box.box()
                log_box.label(text=iface("Installation log"))
                for line in install_snapshot.logs[-3:]:
                    log_box.label(text=line[:180])

        mcp_box = layout.box()
        mcp_box.label(text=iface("Built-in MCP Server"))
        mcp_box.prop(self, "enable_builtin_mcp_server")
        port_row = mcp_box.row()
        port_row.enabled = self.enable_builtin_mcp_server
        port_row.prop(self, "builtin_mcp_port")
        if self.enable_builtin_mcp_server:
            snapshot = get_builtin_mcp_server().snapshot()
            status = iface(str(snapshot["status"]).title())
            mcp_box.label(
                text=iface("Status: {status}").format(status=status)
            )
            if snapshot["status"] == "ready":
                mcp_box.label(text=snapshot["endpoint"])
                row = mcp_box.row(align=True)
                row.operator(
                    "bas.copy_builtin_mcp_config",
                    icon=ui_icon("COPYDOWN"),
                )
                row.operator(
                    "bas.restart_builtin_mcp_server",
                    icon=ui_icon("FILE_REFRESH"),
                )
            elif snapshot["error"]:
                error_row = mcp_box.row()
                error_row.alert = True
                error_row.label(
                    text=snapshot["error"],
                    icon=ui_icon("ERROR"),
                )
                mcp_box.operator(
                    "bas.restart_builtin_mcp_server",
                    icon=ui_icon("FILE_REFRESH"),
                )

    def draw_safety(self, layout: bpy.types.UILayout):
        AgentSecurityPreferences.draw_safety(self, layout)

    def draw_online_update(self, layout):
        UpdateService.draw_update_info(layout)

    def draw_service(self, layout: bpy.types.UILayout) -> None:
        # Account imports preferences indirectly during registration; defer this dependency.
        from ..studio.account import Account
        from ..studio.account.genesis_cp import EXCHANGE_PACKS, exchange_quote, format_genesis_cp
        from ..studio.account.tripo_status import format_credits

        layout.label(text="Service")

        account = Account.get_instance()
        if account.is_logged_in():
            layout.label(
                text=_T("Signed in: {name}").format(name=account.nickname),
                translate=False,
            )
            balance = account.tripo_balance
            tripo_credits = format_credits(balance.available_credits) if balance is not None else ""
            genesis_cp = format_genesis_cp(account.genesis_cp)
            layout.label(text=f"{_T('Tripo credits')}: {tripo_credits or '--'}", translate=False)
            layout.label(text=_T("Tripo credits pay for image, video and 3D model generation, and can be exchanged for Genesis CP."), translate=False)
            layout.label(text=f"{_T('Genesis CP')}: {genesis_cp or '--'}", translate=False)
            layout.label(text=_T("Genesis CP pays for official model conversations and web searches in Agent Mode."), translate=False)
            exchange = layout.column()
            exchange.label(text=_T("Exchange Genesis CP"), translate=False)
            for pack in EXCHANGE_PACKS:
                quote = exchange_quote(pack)
                exchange_row = exchange.row(align=True)
                exchange_row.enabled = (
                    not account.exchange_busy
                    and (balance is None or balance.available_credits >= quote.cost_credits)
                )
                exchange_row.label(
                    text=_T("Spend {cost} Tripo credits").format(
                        cost=format_credits(quote.cost_credits),
                    ),
                    translate=False,
                )
                exchange_op = exchange_row.operator(
                    "bas.exchange_genesis_cp",
                    text=_T("Receive {cp} Genesis CP").format(
                        cp=format_genesis_cp(quote.estimated_cp),
                    ),
                )
                exchange_op.pack = pack
            if account.exchange_busy:
                exchange.label(text=_T("Exchanging"), icon="TIME", translate=False)
            actions = layout.row(align=True)
            actions.operator("bas.logout_account_auth")
            refresh_icon = "CHECKMARK" if time.monotonic() < getattr(
                account, "credits_refresh_succeeded_until", 0.0
            ) else ui_icon("FILE_REFRESH")
            actions.operator("bas.refresh_account_credits", text="", icon=refresh_icon)
        elif account.is_waiting_for_login():
            login = account.tripo_login
            status = "Waiting for sign-in..." if login.flow.user_code else "Requesting verification code..."
            layout.label(text=_T(status), translate=False)
            if login.flow.user_code:
                layout.label(
                    text=_T("Verification code: {code}").format(code=login.flow.user_code),
                    translate=False,
                )
                if login.code_copied:
                    copied_row = layout.row(align=True)
                    copied_row.alignment = "LEFT"
                    copied_row.label(
                        text=_T("Tripo verification code copied to the clipboard"),
                        translate=False,
                    )
                    copied_row.label(text="", icon="CHECKMARK")
                layout.label(text=_T("Paste the code on the authorization page"), translate=False)
        else:
            layout.label(text="Not signed in")
            layout.operator("bas.login_account_auth")


class BAS_OT_reset_studio_display_layout(bpy.types.Operator):
    bl_idname = "bas.reset_studio_display_layout"
    bl_label = "Restore recommended layout"
    bl_description = "Restore automatic display sizing and recommended panel positions"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    def execute(self, context):
        addon = context.preferences.addons.get(base_name)
        if addon is None:
            return {"CANCELLED"}
        restore_recommended_display_layout(addon.preferences, context)
        return {"FINISHED"}


def _fixed_storage_paths(output_cache_dir: str) -> list[tuple[str, str]]:
    """Folders the add-on picks itself; shown for reference, changed only through the rows above."""
    # Delayed import: the history package imports Studio modules that import preferences.
    from ..studio.clients.history.media import history_media_root

    data = app_data_dir()
    try:
        history = str(history_media_root(output_cache_dir))
    except (OSError, RuntimeError, ValueError):
        history = ""
    return [
        ("Generation history folder", history),
        ("Add-on data folder", str(data)),
        ("Add-on cache folder", str(data / "cache")),
        ("Log folder", str(data / "logs")),
        ("Temporary files folder", str(Path(tempfile.gettempdir()) / APP_DIR_NAME)),
    ]


def _draw_storage_path_row(layout: bpy.types.UILayout, label: str, path: str, operator: str = "", *,
                           alert: bool = False) -> None:
    """One row: name, the gray path (click opens the folder), and a folder button when it can change."""
    split = layout.split(factor=0.25, align=True)
    split.label(text=label)
    row = split.row(align=True)
    path_button = row.row(align=True)
    path_button.active = False
    path_button.alert = alert
    path_button.alignment = "LEFT"
    if path:
        path_button.operator("wm.path_open", text=path, emboss=False).filepath = path
    else:
        path_button.label(text="-")
    if operator:
        row.operator(operator, text="", icon=ui_icon("FILE_FOLDER"))


class BAS_OT_choose_output_cache_dir(bpy.types.Operator):
    bl_idname = "bas.choose_output_cache_dir"
    bl_label = "Choose output folder"
    bl_description = "Choose the folder for generated files and temporary references"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    directory: bpy.props.StringProperty(subtype="DIR_PATH")
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        addon = context.preferences.addons.get(base_name)
        if addon is not None:
            self.directory = str(addon.preferences.output_cache_dir)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        directory = bpy.path.abspath(self.directory).strip()
        addon = context.preferences.addons.get(base_name)
        if not directory or addon is None:
            return {"CANCELLED"}
        addon.preferences.output_cache_dir = directory
        return {"FINISHED"}


class BAS_OT_asset_library_move_progress(bpy.types.Operator):
    """Hold every input while the asset library moves; Escape cancels the copy."""

    bl_idname = "bas.asset_library_move_progress"
    bl_label = "Moving asset library"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if not AssetLibraryService.moving():
            return {"CANCELLED"}
        self._timer = context.window_manager.event_timer_add(0.1, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        job = AssetLibraryService.move_job
        if event.type == "ESC" and event.value == "PRESS" and job is not None:
            job.cancel()
        if job is not None and job.running:
            if event.type == "TIMER":
                for area in context.screen.areas if context.screen is not None else ():
                    area.tag_redraw()
                fraction = job.progress.fraction
                percent = f" {int(fraction * 100)}%" if fraction is not None else ""
                context.workspace.status_text_set(_T(MOVE_PHASE_LABELS[job.progress.phase]) + percent)
            # Consume every event: nothing else may run while files move.
            return {"RUNNING_MODAL"}
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)
        if job is not None:
            if job.state == "done":
                self.report({"INFO"}, _T("The asset library was moved."))
            elif job.state == "cancelled":
                self.report({"WARNING"}, _T("Move canceled. The asset library stays in its original folder."))
            else:
                self.report({"ERROR"}, _T("The move failed. The asset library stays in its original folder.")
                            + " " + _T(job.error))
        return {"FINISHED"}


class BAS_OT_change_asset_library_path(bpy.types.Operator):
    bl_idname = "bas.change_asset_library_path"
    bl_label = "Change asset library path"
    bl_description = "Move the whole asset library into an empty folder"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    directory: bpy.props.StringProperty(subtype="DIR_PATH")
    filter_folder: bpy.props.BoolProperty(default=True, options={"HIDDEN"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if AssetLibraryService.root_controlled_by_environment():
            cls.poll_message_set(_T("Asset library path is controlled by the environment"))
            return False
        if AssetLibraryService.moving():
            cls.poll_message_set(_T("Wait for the asset library move to finish"))
            return False
        return True

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        self.directory = str(AssetLibraryService.get_instance().store.root)
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        directory = bpy.path.abspath(self.directory).strip()
        if not directory:
            return {"CANCELLED"}
        try:
            mode = AssetLibraryService.change_root(Path(directory))
        except (OSError, ValueError, RuntimeError) as error:
            self.report({"ERROR"}, _T(str(error)))
            return {"CANCELLED"}
        if mode == "move":
            bpy.ops.bas.asset_library_move_progress("INVOKE_DEFAULT")
        return {"FINISHED"}


class BAS_OT_restore_clear_confirmations(bpy.types.Operator):
    bl_idname = "bas.restore_clear_confirmations"
    bl_label = "Restore clear confirmations"
    bl_description = "Ask again before clear actions you set to Don't ask again"
    bl_translation_context = OPS_TCTX
    bl_options = {"INTERNAL"}

    def execute(self, context):
        addon = context.preferences.addons.get(base_name)
        if addon is None:
            return {"CANCELLED"}
        addon.preferences.skipped_clear_confirmations = ""
        self.report({"INFO"}, _T("Clear confirmations restored"))
        return {"FINISHED"}


def _restore_theme_preference_identity(identity: "ThemeIdentity") -> None:
    """Rollback raw storage even when its previous ID is no longer public."""
    # AddonPreferences does not support swapping this registered EnumProperty
    # in place. Read/write the same saved block using the private integer RNA
    # class, then restore the real public declaration. Callers must reacquire
    # their preferences handle after this exceptional rollback path.
    probe_registered = False
    bpy.utils.unregister_class(BlenderAIStudioPref)
    try:
        bpy.utils.register_class(_BASThemePreferenceProbe)
        probe_registered = True
        preferences = bpy.context.preferences.addons[base_name].preferences
        if identity.is_set:
            if type(identity.raw) is not int:
                raise ValueError("Native theme rollback requires the original RNA integer")
            preferences.ui_theme = identity.raw
        else:
            preferences.property_unset("ui_theme")
    finally:
        if probe_registered:
            bpy.utils.unregister_class(_BASThemePreferenceProbe)
        bpy.utils.register_class(BlenderAIStudioPref)


def register():
    from ..addon_identity import (
        capture_disabled_legacy_preferences,
        legacy_theme_identity,
        migrate_legacy_preferences,
    )

    for cls in bas_place_tool_display_prefs_classes():
        bpy.utils.register_class(cls)
    for cls in bas_scatter_tool_prefs_classes():
        bpy.utils.register_class(cls)
    for cls in agent_security_classes():
        bpy.utils.register_class(cls)
    for cls in agent_generation_classes():
        bpy.utils.register_class(cls)
    for cls in agent_provider_preference_classes():
        bpy.utils.register_class(cls)
    capture_disabled_legacy_preferences(BlenderAIStudioPref)
    original_theme = _capture_theme_preference()
    if original_theme is None or not original_theme[0]:
        original_theme = legacy_theme_identity() or original_theme
    bpy.utils.register_class(BlenderAIStudioPref)
    bpy.utils.register_class(BAS_OT_reset_studio_display_layout)
    bpy.utils.register_class(BAS_OT_choose_output_cache_dir)
    bpy.utils.register_class(BAS_OT_asset_library_move_progress)
    bpy.utils.register_class(BAS_OT_change_asset_library_path)
    bpy.utils.register_class(BAS_OT_restore_clear_confirmations)
    addon = bpy.context.preferences.addons.get(base_name)
    if addon is not None:
        preferences = addon.preferences
        migrate_legacy_preferences(preferences)
        from ..studio.customization import configure_persistence
        from ..customization_bootstrap import existing_installation_hint

        configure_persistence(_save_customization_preferences)
        # Config-backed virtual RNA properties are always materialized by
        # Blender and may expose defaults different from RNA's zero default.
        # They are not stored RNA evidence; their config files were captured
        # before imports created defaults. Never evaluate those getters here.
        virtual_properties = {
            name for owner in BlenderAIStudioPref.__mro__
            for name, declaration in owner.__dict__.get("__annotations__", {}).items()
            if ((isinstance(declaration, bpy.props._PropertyDeferred)
                 and ("get" in declaration.keywords or "set" in declaration.keywords))
                or (isinstance(declaration, str)
                    and ("get=" in declaration or "set=" in declaration)))
        }
        saved_user_values = any(
            prop.identifier not in {"rna_type", "bl_idname"}
            and not prop.identifier.startswith(("customization_", "ui_theme_migration_"))
            and prop.identifier not in virtual_properties
            and not prop.is_readonly
            and not prop.is_skip_save
            and preferences.is_property_set(prop.identifier)
            and prop.type in {"BOOLEAN", "INT", "FLOAT", "STRING", "ENUM"}
            and (prop.identifier in {"ui_theme", "sound_enabled", "ui_scale_mode", "ui_pre_scale",
                                     "settings_density", "corner_smoothing", "corner_radius_scale"}
                 or getattr(preferences, prop.identifier) != prop.default)
            for prop in preferences.bl_rna.properties
        )
        _initialize_customization_preferences(preferences, existing_user=bool(existing_installation_hint() or saved_user_values),
                                              theme_identity=original_theme)
        from ..studio.gui.display_scale import effective_scale_mode

        if (
            not preferences.is_property_set("ui_scale_mode")
            and effective_scale_mode(preferences) == "CUSTOM"
        ):
            # Match the visible native preference to the retained legacy size.
            # New installations remain AUTO without writing a custom scale.
            preferences.ui_scale_mode = "CUSTOM"
        theme_manager.set_theme(preferences.ui_theme)
        theme_manager.set_corner_style(preferences.ui_corner_style)
        theme_manager.set_corner_smoothing(
            getattr(preferences, "corner_smoothing", 0.0)
        )
        theme_manager.set_corner_radius_scale(
            getattr(preferences, "corner_radius_scale", 1.0)
        )
        theme_manager.set_corner_smoothing_scope(
            getattr(preferences, "corner_smoothing_scope", "CONTROLS")
        )
        _update_customization_feedback(preferences, bpy.context)
        configure_proxy(preferences.proxy_enabled, preferences.proxy_url)
        configure_webhook(
            preferences.webhook_enabled,
            preferences.webhook_provider,
            preferences.webhook_url,
            preferences.webhook_secret,
        )
    # 初始化音效管理器(延迟到首次使用时加载主题)


def unregister():
    from ..studio.customization import configure_persistence

    _cancel_initial_customization_save()
    configure_persistence(None)
    cancel_virtual_asset_test()
    SoundManager.reset()
    configure_proxy(False, "")
    configure_webhook(False, DEFAULT_PROVIDER, "", "")
    bpy.utils.unregister_class(BAS_OT_restore_clear_confirmations)
    bpy.utils.unregister_class(BAS_OT_change_asset_library_path)
    bpy.utils.unregister_class(BAS_OT_asset_library_move_progress)
    bpy.utils.unregister_class(BAS_OT_choose_output_cache_dir)
    bpy.utils.unregister_class(BAS_OT_reset_studio_display_layout)
    bpy.utils.unregister_class(BlenderAIStudioPref)
    for cls in reversed(agent_provider_preference_classes()):
        bpy.utils.unregister_class(cls)
    for cls in reversed(agent_generation_classes()):
        bpy.utils.unregister_class(cls)
    for cls in reversed(agent_security_classes()):
        bpy.utils.unregister_class(cls)
    for cls in reversed(bas_scatter_tool_prefs_classes()):
        bpy.utils.unregister_class(cls)
    for cls in reversed(bas_place_tool_display_prefs_classes()):
        bpy.utils.unregister_class(cls)
