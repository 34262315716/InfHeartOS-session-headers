from __future__ import annotations

import time
import webbrowser
from threading import Thread
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .types import AIStudioPanelType
from .utils import _T, open_dir
from .widgets.common_buttons import (
    draw_help_button,
)
from ..agent.config import AgentConfig, WEB_INTEGER_LIMITS
from ..agent.reply_style import CUSTOM_INSTRUCTIONS_LIMIT
from ..agent.visibility.demo import SPEEDS as DEMO_SPEEDS
from ..agent.ui.model_reasoning_control import (
    draw_reasoning_style_preview, measure_reasoning_style_preview,
)
from ..agent.ui.reasoning_defaults_settings import GenesisReasoningDefaultsSettings
from ..model_services.config import get_shared_config
from ..model_services.settings_ui import ModelServicesSettings
from ..component.account_center import AccountCenter
from ..component.wallet_companion import LOOKS as COMPANION_LOOKS
from ..component.online_generation_history import OnlineGenerationHistory
from ..component.online_history_window import OnlineHistoryWindow
from ..component.recognition_settings_ui import RecognitionSettingsUI
from ..component.start_page_preferences import set_start_page_on_startup
from ..audio.sound_manager import (
    SoundManager,
    SoundTheme,
    _SOUNDS_ROOT,
    get_voice_locale,
)
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import (
    push_button_help,
    push_button_transparent,
    push_combo_child_content,
    push_combo_popup_items,
    push_panel_body,
    push_scrollbar,
    push_single_button_color,
    push_text_input,
)
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.app.themes import get_theme, theme_manager
from ..gui.app.themes.presentation import is_palette_theme
from ..gui.controls import (
    Button,
    Drag,
    Dropdown,
    SegmentedControl,
    drag_style,
    dropdown_style,
    segmented_control_min_width,
    segmented_control_style,
    text_button_style,
)
from ..gui.display_scale import effective_scale_mode, ui_unit, window_chrome_unit
from ..gui.feedback_policy import focus_enabled, set_focus_enabled
from ..customization import first_run_state
from ..customization.presence import presence_differences
from ..gui.settings_surfaces import (
    ACCENT as _SETTINGS_ACCENT, HOVER as _SETTINGS_HOVER,
    MUTED as _SETTINGS_MUTED, PANEL_BG as _SETTINGS_PANEL_BG,
    SURFACE_BG as _SETTINGS_SIDEBAR_BG, SURFACE_EDGE as _SETTINGS_DIVIDER,
    TEXT as _SETTINGS_TEXT, draw_settings_selection, draw_settings_surface,
)
from ..gui.settings_choices import (
    draw_compact_swatch_chips,
    draw_settings_choices,
    settings_choice_height,
)
from ..gui.refresh_icon_button import draw_refresh_icon_button, draw_refresh_icon_visual
from ..gui.scene_surfaces import scene_button
from ..gui.texture import TexturePool
from ..gui.material_symbols import material_icon
from ..gui.app.themes.update_presentation import update_presentation_colors
from ..gui.components.update_presentation import (
    ChangelogView,
    UpdateFonts,
    VersionCardSpec,
    draw_changelog,
    draw_update_dot,
    draw_version_card,
    layout_changelog,
    version_card_height,
)
from ..gui.tooltip import request_item_tooltip
from ..gui.widgets import (
    CustomWidgets,
    DEFAULT_CHILD_FLAGS,
    try_backspace_reset,
    with_child,
)
from ..gui.paint import (
    record_translation_item,
    draw_centered_icon,
    draw_dropdown_arrow,
    draw_ellipsized_text,
    draw_smooth_rect,
    draw_smooth_rect_filled,
)
from ..gui.window_bounds import get_viewport_safe_rect
from ..assets import AssetLibraryService
from ..ops import FileCallbackRegistry
from ...i18n.locales import AUTOMATIC_LANGUAGE, LANGUAGE_NAMES, SUPPORTED_LOCALES
from ...i18n.proofreading import INDEX_PACKAGED
from ...logger import logger
from ...network import check_proxy
from ...online_update_addon import UpdateService
from ...notification.webhook_providers import WEBHOOK_PROVIDER_ITEMS
from ...update_changelog import ChangelogBlock
from ...utils import get_addon_version, get_addon_version_str, get_pref

if TYPE_CHECKING:
    from .app import AIStudio


_AUDIO_CARD_MAX_HEIGHT = 200.0
_UNIFIED_SETTINGS_POPUP_ID = "##UnifiedAIStudioSettings"
# Reference palette from the supplied settings artwork.  Structural surfaces
# stay neutral so the window keeps the same visual hierarchy across themes;
# setting controls still use the active Studio theme where appropriate.
_SETTINGS_CATEGORY_MUTED = (128 / 255, 128 / 255, 128 / 255, 1.0)
_SETTINGS_CATEGORY_ACTIVE = (1.0, 1.0, 1.0, 1.0)
_SETTINGS_CATEGORY_GROUP = (166 / 255, 166 / 255, 166 / 255, 1.0)
_SETTINGS_SEARCH_ICON_TINT = (1.0, 1.0, 1.0, 0.4)
# The settings center is a focused modal surface. Keep its dim independent of
# the shared theme value used by smaller, less intrusive popups.
_SETTINGS_MODAL_DIM = (0.0, 0.0, 0.0, 0.90)
_SETTINGS_ORIGINAL_COLORS = {
    name: value for name, value in tuple(globals().items())
    if name.startswith("_SETTINGS_") and isinstance(value, tuple) and len(value) == 4
}
_settings_palette_theme = None


def _refresh_settings_palette() -> None:
    """Resolve once per theme, preserving the flagship's authored settings plate."""
    global _settings_palette_theme
    theme = get_theme()
    if theme is _settings_palette_theme:
        return
    _settings_palette_theme = theme
    globals().update(_SETTINGS_ORIGINAL_COLORS)
    if not is_palette_theme(theme):
        return
    palette = theme.palette
    globals().update({
        "_SETTINGS_PANEL_BG": palette.bg_base,
        "_SETTINGS_SIDEBAR_BG": palette.surface,
        "_SETTINGS_DIVIDER": palette.border,
        "_SETTINGS_ACCENT": theme.controls.buttons.selected.fill.normal,
        "_SETTINGS_TEXT": palette.text,
        "_SETTINGS_MUTED": palette.text_muted,
        "_SETTINGS_HOVER": palette.surface_hovered,
        "_SETTINGS_CATEGORY_MUTED": palette.text_muted,
        "_SETTINGS_CATEGORY_ACTIVE": theme.controls.buttons.selected.label.normal,
        "_SETTINGS_CATEGORY_GROUP": palette.text_muted,
        "_SETTINGS_SEARCH_ICON_TINT": palette.text_muted,
        "_SETTINGS_MODAL_DIM": (0.0, 0.0, 0.0, 0.48),
    })


_SETTINGS_MARGIN_X_PX = 40.0
_SETTINGS_MARGIN_Y_PX = 32.0
# ``分组 1.svg`` is a 1986 x 1251 design.  The supplied UI screenshot places
# it at roughly 94% x 93% of the usable viewport, so structural dimensions
# are derived from this design scale instead of fixed ImGui pixels.
_SETTINGS_REFERENCE_WIDTH_RATIO = 0.94
_SETTINGS_REFERENCE_HEIGHT_RATIO = 0.93
_SETTINGS_DESIGN_WIDTH = 1980.0
_SETTINGS_DESIGN_HEIGHT = 1150.0
_SETTINGS_MIN_WIDTH_PX = 980.0
_SETTINGS_MIN_HEIGHT_PX = 620.0
_SETTINGS_MAX_WIDTH_PX = 2400.0
_SETTINGS_MAX_HEIGHT_PX = 1600.0
_SETTINGS_SIDEBAR_DEFAULT_RATIO = 0.225
_SETTINGS_SIDEBAR_MIN_RATIO = 0.18
_SETTINGS_SIDEBAR_MAX_RATIO = 0.34
_SETTINGS_SIDEBAR_DEFAULT_DESIGN_WIDTH = 430.0
_SETTINGS_SIDEBAR_MIN_DESIGN_WIDTH = 330.0
_SETTINGS_SIDEBAR_MAX_DESIGN_WIDTH = 680.0
_SETTINGS_CONTENT_MIN_DESIGN_WIDTH = 720.0
_SETTINGS_SIDEBAR_SPLITTER_WIDTH = 18.0
_SETTINGS_SIDEBAR_CONTENT_GAP = 4.0
_SETTINGS_ACCOUNT_LEFT_INSET = 80.0
_SETTINGS_ACCOUNT_RIGHT_INSET = 70.0
_SETTINGS_DETAIL_LEFT_INSET = 40.0
_SETTINGS_DETAIL_RIGHT_INSET = 40.0
_SETTINGS_CATEGORY_ICONS = {
    "account": "settings/categories/account",
    "home": "settings/categories/overview",
    "interface": "settings/categories/appearance",
    "creation": "settings/categories/generation",
    "storage": "settings/categories/media",
    "developer": "settings/categories/advanced",
    "preferences": "settings/categories/appearance",
    "interaction": "settings/categories/agent",
    "audio": "settings/categories/appearance",
    "effects": "settings/categories/advanced",
    "appearance": "settings/categories/appearance",
    "welcome": "settings/categories/appearance",
    "generation": "settings/categories/generation",
    "agent": "settings/categories/agent",
    "recognition": "settings/categories/agent",
    "tools": "settings/categories/tools",
    "safety": "settings/categories/safety",
    "media": "settings/categories/media",
    "network": "settings/categories/tools",
    "updates": material_icon("update"),
    "advanced": "settings/categories/advanced",
}
_SETTINGS_SEARCH_ICON = "settings/categories/search"
# One companion level sets heroes, cards and commentary; each stays adjustable.
_PRESENCE_CHOICES = (
    ("FOCUS", "Efficient", "Silent, without commentary, heroes or cards"),
    ("QUIET", "Simple", "Only what the task needs"),
    ("STANDARD", "Standard", "Suggestions and status when useful"),
    ("EXPRESSIVE", "Companion", "Heroes, card hands and live commentary"),
)
# The mode row's line under its label, and each mode's hover card (customization.presence).
_MODE_SUMMARIES = {
    "FOCUS": "Silent · no commentary · heroes and cards hidden",
    "QUIET": "Muted · no commentary · heroes and cards hidden",
    "STANDARD": "Sounds on · status bar commentary · cards shown",
    "EXPRESSIVE": "Sounds and speech · dialogue commentary · heroes and cards shown",
}
_MODE_DETAILS = {
    "FOCUS": ("Turns off every sound, including videos and audio you play", "Turns off commentary",
              "Hides the hero bar and cards",
              "Prices, approvals and errors still show"),
    "QUIET": ("Turns off automatic sounds; media you play keeps its sound", "Turns off commentary",
              "Hides the hero bar and cards"),
    "STANDARD": ("Interface sounds and task alerts", "Status bar commentary", "Shows cards; the hero bar stays hidden"),
    "EXPRESSIVE": ("Interface sounds, task alerts and character speech", "Dialogue commentary",
                   "Shows the hero bar and card hands"),
}
_MODE_DIFFERENCES = {
    "sounds": "sounds", "speech": "character speech", "narration": "commentary", "hero_bar": "hero bar",
    "cards": "cards", "celebration": "celebration",
}


@dataclass
class _InstructionsDraft:
    """Custom instructions typed but not saved; kept until Blender closes, whichever page shows the box."""
    text: str | None = None


_CUSTOM_INSTRUCTIONS_DRAFT = _InstructionsDraft()


@dataclass
class _SearchRender:
    """One page drawn into the search results: only its matching rows, under a header naming where they live."""
    category: str
    page: str
    section: str = ""
    section_match: bool = False
    shown: str | None = None
    row_id: str = ""
    rows: int = 0


# The Common page only mirrors rows owned by other pages; search shows each row once, on its owner.
_SEARCH_MIRRORS = frozenset({"home"})
_SETTINGS_RESET_ICON = "panels/world_env/reload"
_SETTINGS_ADVANCED_SECTION_DEFAULTS = {
    "development_endpoints": False,
    "model_purposes": False,
    "model_usage": False,
    "runtime": False,
}
_SETTINGS_CATEGORY_GROUPS = (
    (
        "Account Center",
        (
            ("account", "Account Center", "Profile, Tripo credits, and account access"),
        ),
    ),
    (
        "Common Settings",
        (
            ("home", "Common Settings", "Frequently used display, sound and interaction settings"),
        ),
    ),
    (
        "Interface & Sound",
        (
            ("appearance", "Appearance & Layout", "Theme, sizing, corners and viewport"),
            ("interaction", "Interaction & Alerts", "Assistant, cards, suggestions and progress"),
            ("audio", "Sound and narration", "Mute, interface sounds, task alerts and speech"),
            ("welcome", "Welcome page", "Choose built-in or custom welcome page media"),
            ("effects", "Effects & Resources", "Display budget, motion and previews"),
            ("preferences", "Use preferences", "Customize your OS and reopen onboarding"),
        ),
    ),
    (
        "Models & Creation",
        (
            ("generation", "Models & Services", "Text, vision, generation models and connectivity"),
            ("agent", "Agent", "Conversation behavior, tools and web access"),
            ("recognition", "Smart recognition", "Recognition engine, focuses, and discovery"),
            ("tools", "Tools & Extensions", "Local tools, MCP, and external bridges"),
        ),
    ),
    (
        "Network & Connections",
        (
            ("network", "Network & Privacy", "Proxy, privacy, and message delivery"),
        ),
    ),
    (
        "Safety & Privacy",
        (
            ("safety", "Safety & Permissions", "Permissions, uploads, and budgets"),
        ),
    ),
    (
        "Files & Storage",
        (
            ("media", "Data & Storage", "Output, references, previews, and privacy"),
        ),
    ),
    (
        "About & Updates",
        (
            ("updates", "About & Updates", "Version, release notes and online updates"),
        ),
    ),
    (
        "Developer Options",
        (
            ("advanced", "Developer Options", "Diagnostics and experimental features"),
        ),
    ),
)
_SETTINGS_PRIMARY_DEFAULTS = {
    "interface": "appearance", "creation": "generation",
    "storage": "media", "developer": "advanced",
}
_SETTINGS_PRIMARY_IDS = {category: group for group, category in _SETTINGS_PRIMARY_DEFAULTS.items()}
_SETTINGS_ESSENTIAL_ROWS = frozenset({
    "security_profile", "auto_approve_generation", "allow_reference_uploads",
    "max_credits_per_request", "max_credits_per_session", "max_credits_per_day",
    "restore_safe_defaults", "clear_permission_audit", "collect_version_data",
    "focus_engine", "focus_engine_status", "focus_background_run",
    "focus_auto_insert", "focus_manage_models",
    "disable_system_prompt", "agent_max_retries", "agent_web:enabled", "agent_web:cache_ttl_seconds",
    "output_cache_dir", "asset_library_path", "save_generated_images_to_cloud", "webhook_enabled",
    "webhook_url", "webhook_secret", "enable_builtin_mcp_server", "builtin_mcp_port",
    "restart_builtin_mcp_server", "enable_experimental_features", "use_dev_environment",
    "dev_api_base_url", "dev_tripo_api_base_url", "dev_tripo_token", "use_tripo_staging", "feedback_muted",
    "reverse_legacy_pending", "background_removal", "retry_model_migration",
    "skip_legacy_models", "simulate_first_install", "clear_skipped_update", "corner_smoothing", "section:development_endpoints",
})
_SETTINGS_ESSENTIAL_HEADINGS = frozenset({"Web access", "Safety & Permissions"})
# Reply detail choices; the IDs are agent.reply_style.REPLY_DETAILS.
_REPLY_DETAIL_CHOICES = (
    ("model_default", "Model default", ""),
    ("concise", "Concise", ""),
    ("balanced", "Moderate", ""),
    ("detailed", "Detailed", ""),
)
# Creation method choices; the IDs are agent.creation_strategy.CREATION_MODES.
_CREATION_MODE_CHOICES = (
    ("auto", "Auto", ""),
    ("generate", "Generate first", ""),
    ("manual", "Model by hand", ""),
)
# The generation placeholder's working effects (gui/scene_box_fx.EFFECT_CHOICES), the default first.
_PLACEHOLDER_EFFECT_CHOICES = (
    ("sweep", "Light sweep", ""), ("holo", "Hologram", ""), ("gather", "Gathering particles", ""),
    ("wire", "Growing wireframe", ""), ("voxel", "Voxel fill", ""), ("breath", "Breathing glow", ""),
    ("solid", "Scan plane", ""), ("random", "Random", ""),
)
_SETTINGS_VISUAL_CHOICES = {
    "ui_theme": "swatches", "settings_density": "density", "ui_corner_style": "corners",
    "ui_effects_profile": "effects", "assistant_presence": "presence",
    "card_presentation": "cards", "activity_narration_mode": "narration",
    "ui_scale_mode": "segments", "corner_smoothing_scope": "segments",
    "suggestion_policy": "segments", "activity_narration_frequency": "segments",
    "activity_narration_tone": "segments", "activity_celebration": "segments",
    "activity_island_size": "segments", "agent_append_behavior": "segments",
    "reference_thumbnail_display_mode": "segments", "bas_place_align_mode": "segments",
    "bas_corner_drag": "segments", "generation_placeholder_progress": "segments",
}
_SETTINGS_CATEGORIES = tuple(
    category
    for _group_label, categories in _SETTINGS_CATEGORY_GROUPS
    for category in categories
)
_SETTINGS_SEARCH_TERMS = {
    "recognition": ("Smart recognition", "Recognition engine", "Focus", "Discovery", "Follow the conversation model", "识别", "焦点"),
    "account": ("Sign In / Sign Up", "Sign Out", "profile", "nickname", "credits", "balance", "Recharge"),
    "preferences": ("Customize", "Quick start", "Deep customization", "定制", "偏好"),
    "interaction": ("Narration mode", "Narration frequency", "Action cards", "Cards and heroes", "Hero command bar", "Follow-up suggestions", "Assistant presence", "Temporary focus", "Open subagent windows", "Drag and drop", "Return to history after scene drop", "播报", "提醒", "建议", "卡牌", "英雄",
                    "Aurora companion", "Show Aurora in the viewport", "Opacity", "Brightness", "Bottom fade", "Aurora", "Master", "阿萝拉", "伙伴", "不透明度", "亮度",
                    "渐隐"),
    "audio": ("Sound", "Character speech", "Voice", "Mute", "Volume", "Enable sound effects", "Sound theme", "Master volume", "Choose voice theme", "音效", "声音", "语音", "静音"),
    "effects": ("Performance", "Effects", "Reduce motion", "Resource", "性能", "动效", "资源"),
    "appearance": ("Interface Language", "Language", "语言", "Studio theme", "UI scale", "Corner smoothing", "Global corner radius", "Corner smoothing scope", "Common controls", "Studio surfaces", "Settings density", "Compact", "Comfortable", "viewport", "Image plane HUD", "Board navigation", "Generation History", "Agent Mode", "Reasoning control style", "Electronic energy bar", "LED level modules", "AGENT", "思考档位", "电子", "LED"),
    "welcome": ("Welcome page", "Welcome page media", "Custom image", "Custom video", "Static thumbnail", "欢迎页", "主视觉", "缩略图"),
    "generation": ("Models & Services", "Prompt optimizer", "Model Providers", "Vision", "Default text model", "Default vision model", "模型", "服务", "优化", "反推", "Image source", "Video source", "3D model source", "External fallback", "Built-in model defaults", "Refresh generation models"),
    "agent": (
        "Role label",
        "Default append behavior",
        "Follow-up",
        "Steer",
        "New chat settings",
        "Reuse last",
        "Restore defaults",
        "Manage Agent models",
        "Maximum tool rounds",
        "Maximum request retries",
        "Task token limit",
        "Reply detail",
        "Custom instructions",
        "回复",
        "自定义指令",
        "Creation method",
        "Generate first",
        "Model by hand",
        "创建方式",
        "Web access",
        "Web search",
        "Genesis CP",
    ),
    "tools": ("Enable built-in MCP server", "MCP port", "Placement tool", "Gizmo opacity", "Scatter brush", "extension"),
    "media": ("Output cache directory", "Asset library path", "Reference assets", "Thumbnail fit", "Video hover preview", "Privacy settings initialized", "Share version and hardware data", "Save generated images to cloud"),
    "network": ("Network & Privacy", "Enable proxy", "Proxy URL", "Message webhook", "Enable message webhook", "Webhook provider", "Webhook URL", "Signing secret", "Feishu"),
    "updates": ("Update", "Version", "Check for updates", "Release notes", "Changelog", "Skipped version", "更新", "版本", "更新日志"),
    "safety": ("Security profile", "Auto-approve generation", "Allow reference uploads", "credit cap", "Restore safe defaults", "Clear permission audit"),
    "advanced": ("Experimental features", "Development mode", "Profiler overlay", "Development endpoints", "Prompt optimizer"),
}


def format_checked_at(checked_at: float, now: float) -> str:
    if checked_at <= 0.0:
        return _T("Never")
    minutes = int(max(0.0, now - checked_at) // 60)
    if minutes < 1:
        return _T("just now")
    if minutes < 60:
        return _T("{count} min ago").format(count=minutes)
    if minutes < 24 * 60:
        return _T("{count} h ago").format(count=minutes // 60)
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(checked_at))


@dataclass(frozen=True)
class _SettingsRow:
    """A deferred row; measuring it never invokes its interactive control."""

    key: str
    label: str
    description: str
    draw_control: Callable[[float, float], None]
    control_height: float | Callable[[float], float]


class SettingsPanel:
    def __init__(self, app: "AIStudio"):
        self.app = app
        self._header_state = PanelHeaderState()
        self._provider_header_state = PanelHeaderState()
        self._voice_header_state = PanelHeaderState()
        self._voice_lang_filter = "all"
        self._audio_selection_requested = False
        self._provider_popup_requested = False
        self._update_handoff_requested = False
        self._update_views: tuple[ChangelogView, ...] = ()
        self._update_views_key: tuple[tuple[ChangelogBlock, ...], str, str, tuple[int, ...]] | None = None
        self._unified_open = False
        self._unified_just_opened = False
        self._unified_window_rect: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._unified_category = "account"
        self._unified_search = ""
        self._unified_content_scroll = 0.0
        self._unified_navigation_scroll = 0.0
        self._customization_return: tuple[str, str, dict[str, bool], str, str, float, float] | None = None
        self._customization_restore_scroll: tuple[float, float] | None = None
        self._settings_focus_key = ""
        self._settings_highlight_key = ""
        self._unified_unit = None
        self._unified_heading_count = 0
        self._unified_sidebar_ratio: float | None = None
        self._output_directory_picker = ""
        self._asset_library_picker = ""
        self._proxy_check_running = False
        self._welcome_media_picker = ""
        self._unified_sidebar_width = 0.0
        self._unified_sidebar_limits = (0.0, 0.0)
        self._unified_dropdowns: dict[str, Dropdown] = {}
        self._unified_segments: dict[str, SegmentedControl] = {}
        # Set while a page draws into the search results, and the Open a result asked for.
        self._search_render: _SearchRender | None = None
        self._search_open_request: tuple[str, str] | None = None
        self._unified_drags: dict[str, Drag] = {}
        self._settings_column_rows: list[_SettingsRow] | None = None
        self._settings_layout_density: str | None = None
        self._unified_advanced_sections = dict(_SETTINGS_ADVANCED_SECTION_DEFAULTS)
        self._account_center = AccountCenter(app)
        self._online_history = OnlineGenerationHistory(app)
        self._history_window = OnlineHistoryWindow(app, self._online_history)
        self._agent_config = get_shared_config()
        self._model_services_ui = ModelServicesSettings(self)
        self._reasoning_defaults_ui = GenesisReasoningDefaultsSettings(self)
        self._recognition_settings_ui = RecognitionSettingsUI(self)
        self._agent_config_file_state = self._get_agent_config_file_state()
        self._agent_config_next_check = 0.0

    @property
    def unified_open(self) -> bool:
        return self._unified_open

    def reset_history_window_layout(self) -> None:
        """The generation history window back to its default place and size."""
        self._history_window.reset_layout()

    def shutdown(self) -> None:
        if self._output_directory_picker:
            FileCallbackRegistry.unregister_callback(self._output_directory_picker)
            self._output_directory_picker = ""
        if self._asset_library_picker:
            FileCallbackRegistry.unregister_callback(self._asset_library_picker)
            self._asset_library_picker = ""
        if self._welcome_media_picker:
            FileCallbackRegistry.unregister_callback(self._welcome_media_picker)
            self._welcome_media_picker = ""
        self._history_window.close()
        self._online_history.close()

    def toggle_unified(self) -> None:
        """Toggle the Codex-style settings surface from the Studio sidebar."""
        if self._unified_open:
            self._unified_open = False
            return
        self.open_unified()

    def toggle_history(self) -> None:
        """User entry toggles the browser; navigation requests remain idempotent."""
        self._history_window.toggle()

    @property
    def account_center(self) -> AccountCenter:
        return self._account_center

    def open_account(self, section: str | None = None) -> None:
        """Open the account center scrolled to ``section`` ("wallet", "plan" or "servers")."""
        self.open_unified("account")
        if section is not None:
            self._account_center.request_section(section)

    def open_unified(self, category: str | None = None) -> None:
        """Open the settings center without turning an existing window off."""
        if category == "history":
            self._history_window.open()
            if self._unified_open:
                # Close the native popup from its own draw stack before the browser takes focus.
                self._unified_category = "history"
            return
        if category is not None:
            category = _SETTINGS_PRIMARY_DEFAULTS.get(category, category)
            valid_categories = {key for key, _label, _description in _SETTINGS_CATEGORIES}
            if category not in valid_categories:
                raise ValueError(f"unknown unified settings category: {category!r}")
            self._unified_category = category
        if not self._unified_open:
            self._account_center.reset_comparison_session()
            self._unified_advanced_sections = dict(
                _SETTINGS_ADVANCED_SECTION_DEFAULTS
            )
            self._unified_just_opened = True
        self._unified_open = True

    def draw(self):
        if self._unified_open:
            # Open from the same ID stack that owns begin_popup_modal.  The
            # sidebar and content area use different stacks, so opening from
            # the navigation callback directly would create a different popup
            # ID and leave the modal invisible.
            imgui.open_popup(_UNIFIED_SETTINGS_POPUP_ID)
            self._draw_unified_settings()
            return
        if self.app.active_panel != AIStudioPanelType.SETTINGS:
            return
        dummy_size = 0, 26 / 2
        imgui.push_style_var_x(imgui.StyleVar.CELL_PADDING, get_theme().spacing.panel_header_cell_padding[0])
        imgui.push_style_var_y(imgui.StyleVar.ITEM_SPACING, 0)

        header = draw_panel_header(
            self.app.font_manager, self._header_state, "##LegacySettingsHeader",
            "User", "navigation/settings",
        )
        if header.closed:
            self.app.close_panel()

        # 设置面板
        imgui.dummy(dummy_size)
        if imgui.begin_table("#Engine", 4):
            imgui.table_setup_column("#EngineEle1", imgui.TableColumnFlags.WIDTH_FIXED, 0, 0)
            imgui.table_setup_column("#EngineEle2", imgui.TableColumnFlags.WIDTH_FIXED, 0, 1)
            imgui.table_setup_column("#EngineEle3", imgui.TableColumnFlags.WIDTH_STRETCH, 0, 2)
            imgui.table_setup_column("#EngineEle4", imgui.TableColumnFlags.WIDTH_FIXED, 0, 3)
            imgui.table_next_column()
            self.app.font_manager.push_h2_font()
            imgui.text(_T("Service"))
            self.app.font_manager.pop_font()

            # 小字
            imgui.table_next_column()
            scope = push_button_transparent()
            imgui.push_style_var_y(imgui.StyleVar.BUTTON_TEXT_ALIGN, 0)
            imgui.push_font(None, 12 * GLOBAL_SCALE)
            CustomWidgets.button("API")
            imgui.pop_font()
            imgui.pop_style_var()
            scope.pop()

            imgui.table_next_column()
            imgui.text("")

            imgui.table_next_column()
            draw_help_button(self.app)

            imgui.end_table()
        # 显示API/账号
        if True:
            imgui.dummy((dummy_size[0], dummy_size[1] - 8))

            scope = push_panel_body()
            self.draw_account_panel()
            self.draw_agent_provider_panel()
            self.draw_audio_panel()
            self.draw_asset_library_panel()
            scope.pop()

        # 其他内容
        imgui.dummy(dummy_size)
        if True:
            imgui.push_style_var_y(imgui.StyleVar.ITEM_SPACING, 26)
            self.app.font_manager.push_h1_font()
            for misc in ["Disclaimers", "Feedback", "Community"]:
                imgui.push_id(misc)
                imgui.text(_T(misc))

                imgui.same_line()

                aw = imgui.get_content_region_avail()[0]
                bh = imgui.get_text_line_height()
                bw = aw - bh - imgui.get_style().item_spacing[0]
                imgui.dummy((bw, bh))

                imgui.same_line()

                imgui.push_style_color(imgui.Col.BUTTON, get_theme().controls.buttons.default.fill.normal)
                imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, get_theme().radius.window)
                if CustomWidgets.icon_label_button("common/actions/url", "", "CENTER", (bh, bh), bh * 0.65):
                    url = self.app.urls.get(misc, "")
                    if url:
                        webbrowser.open(url)
                imgui.pop_style_var(1)
                imgui.pop_style_color(1)
                imgui.pop_id()
            self.app.font_manager.pop_font()
            imgui.pop_style_var()

        imgui.pop_style_var(2)

    def draw_account_panel(self):
        self.app.store_panel.draw_login_panel()
        self.app.store_panel.draw_account()

    def draw_agent_provider_panel(self):
        config = self._get_agent_config()
        providers = config.list_provider_configs() if not config.load_error else []
        model_count = sum(len(provider.get("models", ())) for provider in providers)

        scope = push_button_transparent()
        self.app.font_manager.push_h2_font()
        imgui.text(_T("Model Providers"))
        self.app.font_manager.pop_font()
        scope.pop()

        with with_child("##AgentProviderSummary", (0, 0), child_flags=DEFAULT_CHILD_FLAGS):
            if config.load_error:
                imgui.text_colored(
                    get_theme().palette.danger,
                    _T("agent_config.json is invalid"),
                )
            else:
                imgui.text(
                    _T("{providers} providers · {models} models").format(
                        providers=len(providers),
                        models=model_count,
                    )
                )
            if CustomWidgets.button(_T("Manage providers"), (-imgui.FLOAT_MIN, 44)):
                imgui.open_popup("##AgentProviderSettings")

        self._draw_agent_provider_popup(config)

    def _get_agent_config_file_state(self) -> tuple[int, int]:
        try:
            stat = self._agent_config.config_path.stat()
            return stat.st_mtime_ns, stat.st_size
        except OSError:
            return 0, 0

    def _get_agent_config(self) -> AgentConfig:
        now = imgui.get_time()
        if now < self._agent_config_next_check:
            return self._agent_config
        self._agent_config_next_check = now + 0.5
        state = self._get_agent_config_file_state()
        if state != self._agent_config_file_state:
            self._agent_config.reload()
            self._agent_config_file_state = self._get_agent_config_file_state()
        return self._agent_config

    def _set_agent_web_settings(self, **changes: object) -> bool:
        try:
            panel = getattr(self.app, "agent_panel", None)
            service = getattr(panel, "service", None)
            if service is not None:
                service.set_web_settings(**changes)
            else:
                self._agent_config.set_web_settings(**changes)
        except (OSError, TypeError, ValueError) as exc:
            self.app.push_error_message(str(exc))
            return False
        self._reload_agent_config_snapshot()
        return True

    def _set_agent_reply_settings(self, **changes: object) -> bool:
        try:
            panel = getattr(self.app, "agent_panel", None)
            service = getattr(panel, "service", None)
            if service is not None:
                service.set_reply_settings(**changes)
            else:
                self._agent_config.set_reply_settings(**changes)
        except (OSError, TypeError, ValueError) as exc:
            self.app.push_error_message(str(exc))
            return False
        self._reload_agent_config_snapshot()
        return True

    def _set_agent_creation_settings(self, **changes: object) -> bool:
        try:
            panel = getattr(self.app, "agent_panel", None)
            service = getattr(panel, "service", None)
            if service is not None:
                service.set_creation_settings(**changes)
            else:
                self._agent_config.set_creation_settings(**changes)
        except (OSError, TypeError, ValueError) as exc:
            self.app.push_error_message(str(exc))
            return False
        self._reload_agent_config_snapshot()
        return True

    def _set_new_chat_reuse(self, value: str) -> bool:
        reuse = value == "reuse"
        try:
            panel = getattr(self.app, "agent_panel", None)
            service = getattr(panel, "service", None)
            config = service.config if service is not None else self._agent_config
            config.set_new_chat_reuse(reuse)
            if reuse and service is not None:
                # Start from what the current chat shows, so the next new chat matches it.
                session = service.get_session(getattr(panel, "_session_id", ""))
                if session is not None:
                    service.remember_new_chat_settings(session)
        except (OSError, TypeError, ValueError) as exc:
            self.app.push_error_message(str(exc))
            return False
        self._reload_agent_config_snapshot()
        return True

    def _draw_new_chat_settings_row(self) -> bool:
        reuse = self._get_agent_config().new_chat_settings(DEMO_SPEEDS)["reuse"]
        return self._draw_compact_choice_row(
            "agent_new_chat:reuse", "New chat settings",
            "Execute or Plan, Team, Demo, permissions, model and reasoning: a new chat starts with your last "
            "choices, or with the defaults.",
            (("reuse", "Reuse last", "A new chat starts with your last choices."),
             ("defaults", "Restore defaults", "A new chat starts with Execute, Needs confirmation and the default model.")),
            control_width=220.0, current="reuse" if reuse else "defaults",
            on_change=self._set_new_chat_reuse,
        )

    def _reload_agent_config_snapshot(self) -> None:
        self._agent_config.reload()
        self._agent_config_file_state = self._get_agent_config_file_state()
        self._agent_config_next_check = 0.0

    def request_model_providers(self) -> None:
        self._provider_popup_requested = True

    def _draw_agent_provider_popup(self, config: AgentConfig) -> None:
        imgui.set_next_window_size((720, 620), imgui.Cond.ONCE)
        flags = (
            imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
        )
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.panel_padding)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)

        opened = imgui.begin_popup_modal("##AgentProviderSettings", False, flags)[0]
        if opened:
            if draw_panel_header(
                self.app.font_manager, self._provider_header_state, "##AgentProvidersHeader",
                "Model Providers", "settings/categories/agent", theme=theme,
            ).closed:
                imgui.close_current_popup()

            imgui.text_wrapped(
                _T("Configure shared text and vision services.")
            )
            if config.load_error:
                imgui.text_colored(theme.palette.danger, config.load_error)

            if CustomWidgets.button(_T("Add Provider")):
                bpy.ops.bas.edit_agent_provider("INVOKE_DEFAULT")
            imgui.same_line()
            if CustomWidgets.button(_T("Open Config Folder")):
                bpy.ops.wm.path_open(filepath=str(config.data_dir))

            imgui.dummy((0, 4))
            sb_scope = push_scrollbar(theme.palette.input_area_bg)
            child_visible = imgui.begin_child(
                "##AgentProviderList",
                (0, 0),
                imgui.ChildFlags.NONE,
                imgui.WindowFlags.NONE,
            )
            if child_visible:
                providers = (
                    config.list_provider_configs() if not config.load_error else []
                )
                if not providers:
                    imgui.text_wrapped(
                        _T("No custom providers configured. Add one to use your API key.")
                    )
                for provider in providers:
                    self._draw_agent_provider_entry(provider)
            imgui.end_child()
            sb_scope.pop()
            imgui.end_popup()

        imgui.pop_style_color(2)
        imgui.pop_style_var(2)

    def _draw_agent_provider_entry(self, provider: dict) -> None:
        name = str(provider.get("name", ""))
        models = provider.get("models", ())
        models = models if isinstance(models, list) else []
        imgui.push_id(f"provider_{name}")
        imgui.separator()
        self.app.font_manager.push_h2_font()
        imgui.text(
            _T("{name} ({count} models)").format(name=name, count=len(models))
        )
        self.app.font_manager.pop_font()

        if CustomWidgets.button(_T("Fetch Models")):
            bpy.ops.bas.discover_agent_models(
                "INVOKE_DEFAULT",
                provider_name=name,
            )
        imgui.same_line()
        if CustomWidgets.button(_T("Sync Models")):
            bpy.ops.bas.discover_agent_models(
                "INVOKE_DEFAULT", provider_name=name, replace_models=True,
            )
        imgui.same_line()
        if CustomWidgets.button(_T("Add Model")):
            bpy.ops.bas.edit_agent_model("INVOKE_DEFAULT", provider_name=name)
        imgui.same_line()
        if CustomWidgets.button(_T("Edit Provider")):
            bpy.ops.bas.edit_agent_provider("INVOKE_DEFAULT", original_name=name)
        imgui.same_line()
        if CustomWidgets.button(_T("Remove Provider")):
            bpy.ops.bas.remove_agent_provider("INVOKE_DEFAULT", provider_name=name)

        base_url = str(provider.get("base_url", "")).strip()
        imgui.text_wrapped(_T("Base URL: {url}").format(url=base_url))
        key_status = (
            _T("Configured")
            if str(provider.get("api_key", "")).strip()
            else _T("Missing")
        )
        imgui.text(_T("API Key: {status}").format(status=key_status))

        for model in models:
            if not isinstance(model, dict):
                continue
            model_id = str(model.get("id", "")).strip()
            if not model_id:
                continue
            label = str(model.get("label") or model_id)
            imgui.push_id(f"model_{model_id}")
            imgui.bullet_text(label if label == model_id else f"{label} · {model_id}")
            if bool(model.get("supports_vision", False)):
                imgui.same_line()
                imgui.text_disabled(_T("Vision"))
            imgui.same_line()
            if CustomWidgets.button(_T("Edit")):
                bpy.ops.bas.edit_agent_model(
                    "INVOKE_DEFAULT",
                    provider_name=name,
                    original_model_id=model_id,
                )
            imgui.same_line()
            if CustomWidgets.button(_T("Remove")):
                bpy.ops.bas.remove_agent_model(
                    "INVOKE_DEFAULT",
                    provider_name=name,
                    model_id=model_id,
                )
            imgui.pop_id()
        imgui.pop_id()
    def draw_asset_library_panel(self):
        self.app.font_manager.push_h2_font()
        imgui.text(_T("Assets"))
        self.app.font_manager.pop_font()
        asset_library_ui = self.app.asset_library_ui
        label = _T("Manage shared asset library")
        counts = asset_library_ui.library_counts()
        counts_label = (
            asset_library_ui._format_library_counts(counts)
            if counts is not None
            else ""
        )
        style = imgui.get_style()
        available = max(1.0, imgui.get_content_region_avail()[0])
        natural_width = imgui.calc_text_size(label)[0] + style.frame_padding[0] * 2.0
        counts_width = imgui.calc_text_size(counts_label)[0] if counts_label else 0.0
        inline_counts = bool(
            counts_label
            and natural_width + style.item_spacing[0] + counts_width <= available
        )
        button_fn = getattr(
            globals().get("CustomWidgets"),
            "button",
            imgui.button,
        )
        if button_fn(
            label,
            (natural_width if inline_counts else available, 0.0),
        ):
            asset_library_ui.request_manager()
        if counts_label:
            if inline_counts:
                imgui.same_line()
            imgui.text_disabled(counts_label)

    def draw_output_queue_button(self):
        help_url = self.app.client.help_url
        if not help_url:
            return
        scope = push_button_help()
        self.app.font_manager.push_h1_font(24)
        label = _T("Output")
        label_size = imgui.calc_text_size(label)
        fp = imgui.get_style().window_padding
        icon_size = imgui.get_text_line_height_with_spacing()
        spacing = imgui.get_style().item_spacing
        bw = label_size[0] + spacing[0] + icon_size + fp[0]
        if CustomWidgets.icon_label_button("common/actions/folder", label, "CENTER", (bw, 44)):
            open_dir(get_pref().output_cache_dir)
        self.app.font_manager.pop_font()
        scope.pop()

    def draw_audio_panel(self):
        pref = get_pref()
        sm = SoundManager.get_instance()
        theme = sm._theme
        scope = push_button_transparent()
        self.app.font_manager.push_h2_font()
        imgui.text(_T("Sound"))
        self.app.font_manager.pop_font()
        imgui.same_line(0, 4)
        imgui.push_style_var_y(imgui.StyleVar.BUTTON_TEXT_ALIGN, 0)
        imgui.push_font(None, 12 * GLOBAL_SCALE)
        CustomWidgets.button("Mode")
        imgui.pop_font()
        imgui.pop_style_var()
        scope.pop()

        if theme:
            thumb_path = str(theme.theme_dir / theme.metadata.get("thumbnail", "thumbnails.png"))
            lang_key = get_voice_locale()
            name = theme.get_display_name(lang_key)
            desc_raw = theme.metadata.get("short_description", {})
            desc = desc_raw.get(lang_key, desc_raw.get("en", "")) if isinstance(desc_raw, dict) else str(desc_raw)
        else:
            thumb_path = ""
            name = "None"
            desc = _T("No sound theme selected")

        card_h = min(_AUDIO_CARD_MAX_HEIGHT, imgui.get_content_region_avail()[0] * 0.32)
        with with_child("##Audio", (0, 0), child_flags=DEFAULT_CHILD_FLAGS):
            if self._draw_voice_card(
                "audio_current",
                thumb_path,
                name,
                desc,
                (0, card_h),
                rounding=imgui.get_style().frame_rounding,
            ):
                imgui.open_popup("##VoiceSelection")

            self.draw_audio_selection()

        with with_child("##AudioVolume", (0, 0), child_flags=DEFAULT_CHILD_FLAGS):
            changed, vol = CustomWidgets.filled_slider_float(
                "##SoundVolume",
                pref.sound_volume,
                0.0,
                5.0,
                text=_T("Master Volume"),
            )
            if changed:
                pref.sound_volume = vol

    def draw_audio_selection(self):
        pref = get_pref()
        unit = ui_unit(self.app.screen_scale)
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale, area_origin=True)
        imgui.set_next_window_size((max(1.0, min(540.0 * unit, safe.width - 16.0 * unit)),
                                    max(1.0, min(680.0 * unit, safe.height - 16.0 * unit))), imgui.Cond.ALWAYS)
        flags = imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_COLLAPSE | imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS
        theme = get_theme()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.panel_padding)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)
        self.app.font_manager.push_content_font(16.0 * unit)

        if imgui.begin_popup("##VoiceSelection", flags):
            style = imgui.get_style()

            if draw_panel_header(
                self.app.font_manager, self._voice_header_state, "##VoiceSelectionHeader",
                "Voice Selection", "navigation/settings", theme=theme,
                close_id="##VoiceCloseBtn",
            ).closed:
                imgui.close_current_popup()

            imgui.dummy((0, 4))

            lang_labels = {
                "all": _T("All Languages"),
                "en": "English",
                "zh-CN": "中文",
                "ja": "日本語",
            }
            preview = lang_labels.get(self._voice_lang_filter, self._voice_lang_filter)

            scope = push_combo_child_content()
            imgui.push_item_width(-1)

            max_item_width = 0
            for label in lang_labels.values():
                max_item_width = max(max_item_width, imgui.calc_text_size(label)[0])
            max_item_width += 2 * imgui.get_style().frame_padding[0]
            aw = imgui.get_content_region_avail()[0]
            max_item_width = max(aw, max_item_width)

            if CustomWidgets.begin_combo("##VoiceLangFilter", preview):
                items_scope = push_combo_popup_items()
                for key, label in lang_labels.items():
                    is_selected = self._voice_lang_filter == key
                    item_scope = push_single_button_color(theme.controls.dropdown.popup_selected) if is_selected else None
                    if CustomWidgets.button(label, (max_item_width, 0)):
                        self._voice_lang_filter = key
                        imgui.close_current_popup()
                    if item_scope:
                        item_scope.pop()
                items_scope.pop()
                imgui.end_combo()

            imgui.pop_item_width()
            scope.pop()

            imgui.dummy((0, 4))

            avail = imgui.get_content_region_avail()
            card_h = min(_AUDIO_CARD_MAX_HEIGHT * unit, avail[0] * 0.32)
            gap = 2
            max_list_h = card_h * 5 + gap * 4 + style.window_padding[1]
            list_h = max(1.0, min(max_list_h, avail[1] - 76.0 * unit))
            child_flags = imgui.ChildFlags.NONE
            window_flags = imgui.WindowFlags.NONE
            sb_scope = push_scrollbar(get_theme().palette.bg_base)
            if imgui.begin_child("##VoiceList", (avail[0], list_h), child_flags, window_flags):
                lang_key = get_voice_locale()

                current_theme_name = pref.sound_theme
                for d in sorted(_SOUNDS_ROOT.iterdir()):
                    if not d.is_dir():
                        continue
                    theme = SoundTheme.from_dir(d)
                    if not theme.is_valid():
                        continue

                    voice_lang = theme.metadata.get("voice_language", "")
                    if self._voice_lang_filter != "all":
                        if voice_lang and voice_lang != self._voice_lang_filter:
                            continue

                    thumb = str(d / theme.metadata.get("thumbnail", "thumbnails.png"))
                    display_lang = self._voice_lang_filter if self._voice_lang_filter != "all" else lang_key
                    t_name = theme.get_display_name(display_lang)
                    desc_raw = theme.metadata.get("short_description", {})
                    t_desc = desc_raw.get(display_lang, desc_raw.get("en", "")) if isinstance(desc_raw, dict) else str(desc_raw)
                    is_selected = d.name == current_theme_name
                    rounding = 8
                    imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, rounding)
                    with with_child("##Audio", (0, 0), child_flags=imgui.ChildFlags.AUTO_RESIZE_Y):
                        if self._draw_voice_card(
                            f"voice_{d.name}",
                            thumb,
                            t_name,
                            t_desc,
                            (0, card_h),
                            selected=is_selected,
                            rounding=rounding,
                            active_color=(100 / 255, 60 / 255, 200 / 255, 1),
                        ):
                            pref.sound_theme = d.name
                        if CustomWidgets.button(_T("Preview sound") + "##preview_" + d.name):
                            sm = SoundManager.get_instance()
                            sound_path = theme.resolve(sm.build_sound_candidates("button", "click", "voiceselection"))
                            if sound_path:
                                sm.play(sound_path, preview=True)
                        imgui.dummy((0, 4))
                    imgui.pop_style_var()
                imgui.end_child()
            sb_scope.pop()
            imgui.dummy((0, 4))
            purple = (120 / 255, 80 / 255, 220 / 255, 1)
            purple_hover = (140 / 255, 100 / 255, 240 / 255, 1)
            purple_active = (100 / 255, 60 / 255, 200 / 255, 1)
            imgui.push_style_color(imgui.Col.BUTTON, purple)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, purple_hover)
            imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, purple_active)
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, 12)
            if CustomWidgets.icon_label_button("common/status/check_success", _T("Confirm"), align="CENTER", size=(avail[0], 56.0 * unit)):
                imgui.close_current_popup()

            imgui.pop_style_var(1)
            imgui.pop_style_color(3)

            imgui.end_popup()

        self.app.font_manager.pop_font()
        imgui.pop_style_color(2)
        imgui.pop_style_var(2)

    def _draw_voice_card(
        self,
        card_id: str,
        thumbnail_path: str,
        name: str,
        description: str,
        size: tuple[float, float] = (0, 64),
        selected: bool = False,
        rounding: float = 8,
        active_color: tuple[float, float, float, float] | None = None,
    ) -> bool:
        """可复用的音效卡片组件: 左侧正方形缩略图 + 右侧两行文字, 整体可点击。"""
        if active_color is None:
            active_color = get_theme().palette.accent
        width = size[0] if size[0] > 0 else imgui.get_content_region_avail()[0]
        height = size[1]
        screen_pos = imgui.get_cursor_screen_pos()
        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, active_color)
        if selected:
            imgui.push_style_color(imgui.Col.BUTTON, active_color)
            imgui.push_style_color(imgui.Col.BUTTON_HOVERED, active_color)
        clicked = CustomWidgets.button(f"##{card_id}", (width, height))
        if selected:
            imgui.pop_style_color(2)
        imgui.pop_style_color(1)

        dl = imgui.get_window_draw_list()
        actual_h = imgui.get_item_rect_size()[1]
        icon_size = actual_h

        icon_x = screen_pos[0]
        icon_y = screen_pos[1]
        tex_id = TexturePool.get_tex_id(thumbnail_path)
        dl.add_image_rounded(
            tex_id,
            (icon_x, icon_y),
            (icon_x + icon_size, icon_y + icon_size),
            (0, 0),
            (1, 1),
            0xFFFFFFFF,
            rounding,
            imgui.DrawFlags.ROUND_CORNERS_LEFT,
        )

        padding = 10
        text_x = icon_x + icon_size + padding * 2
        top_h = actual_h * 0.68
        bot_h = actual_h * 0.32

        name_size = imgui.calc_text_size(name)
        name_y = screen_pos[1] + (top_h - name_size[1]) * 0.5
        text_col = imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)) if selected else imgui.get_color_u32(imgui.Col.TEXT)
        dl.add_text(
            self.app.font_manager.heavy_font,
            imgui.get_font_size(),
            (text_x, name_y),
            text_col,
            name,
        )

        desc_size = imgui.calc_text_size(description)
        bar_min = (icon_x + icon_size, screen_pos[1] + top_h)
        bar_max = (screen_pos[0] + width, screen_pos[1] + actual_h)
        fill_col = imgui.get_color_u32(imgui.Col.TEXT, 0.2)
        dl.add_rect_filled(
            bar_min,
            bar_max,
            fill_col,
            rounding,
            imgui.DrawFlags.ROUND_CORNERS_BOTTOM_RIGHT,
        )

        desc_y = screen_pos[1] + top_h + (bot_h - desc_size[1]) * 0.5
        dl.add_text((text_x, desc_y), text_col, description)

        return clicked

    # ------------------------------------------------------------------
    # Unified settings surface
    # ------------------------------------------------------------------
    def _draw_unified_settings(self) -> None:
        """Draw the single settings surface used by the Studio sidebar.

        Blender's AddonPreferences remains the persistence layer.  This window
        is intentionally a thin ImGui view over those RNA properties, so the
        existing update callbacks (theme, proxy, MCP, security, and routing)
        continue to be the only source of side effects.
        """
        theme = get_theme()
        _refresh_settings_palette()
        viewport = imgui.get_main_viewport()
        viewport_w, viewport_h = viewport.work_size
        screen_scale = max(float(getattr(self.app, "screen_scale", 1.0)), 1e-6)
        try:
            safe = get_viewport_safe_rect(
                self.app.screen_width,
                self.app.screen_height,
                screen_scale,
                area_origin=True,
            )
            safe_x, safe_y = safe.x_min, safe.y_min
            safe_w, safe_h = safe.width, safe.height
        except (AttributeError, TypeError, ValueError):
            # Lightweight layout tests may not provide a full AIStudio host.
            work_pos = getattr(viewport, "work_pos", (0.0, 0.0))
            safe_x, safe_y = work_pos
            safe_w, safe_h = viewport_w, viewport_h

        # Preserve readable UI metrics as the viewport changes. The artwork's
        # structural units are denser than scene controls; fit the outer shell
        # independently and let its contents reflow instead of shrinking fonts.
        visual_unit = window_chrome_unit(screen_scale)
        margin_x = min(20 * ui_unit(screen_scale), safe_w * .025)
        margin_y = min(16 * ui_unit(screen_scale), safe_h * .025)
        popup_w = max(1.0, min(safe_w - 2 * margin_x, 1600 * ui_unit(screen_scale)))
        popup_h = max(1.0, min(safe_h - 2 * margin_y, 1000 * ui_unit(screen_scale)))

        def unit(value: float) -> float:
            return float(value) * visual_unit

        popup_pos = (
            safe_x + max(0.0, (safe_w - popup_w) * 0.5),
            safe_y + max(0.0, (safe_h - popup_h) * 0.5),
        )

        def px(value: float) -> float:
            return float(value) / screen_scale

        imgui.set_next_window_pos(popup_pos, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((popup_w, popup_h), imgui.Cond.ALWAYS)
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
        )
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (unit(15), unit(15)))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, unit(16))
        # The modal background is drawn explicitly below so the shared corner
        # scope can use the same continuous path as custom Studio surfaces.
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_color(imgui.Col.BORDER, _SETTINGS_DIVIDER)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, _SETTINGS_MODAL_DIM)
        imgui.push_style_color(imgui.Col.POPUP_BG, (0.0, 0.0, 0.0, 0.0))

        opened = imgui.begin_popup_modal(_UNIFIED_SETTINGS_POPUP_ID, False, flags)[0]
        # Only the custom-painted modal shell is transparent. Restore popup
        # backgrounds before its children draw tooltips or nested popups.
        imgui.pop_style_color()
        if not opened:
            self._unified_open = False
            self._unified_window_rect = (0.0, 0.0, 0.0, 0.0)
        else:
            popup_pos_now = imgui.get_window_pos()
            popup_size_now = imgui.get_window_size()
            self._unified_window_rect = (
                float(popup_pos_now[0]),
                float(popup_pos_now[1]),
                float(popup_size_now[0]),
                float(popup_size_now[1]),
            )
            popup_min = popup_pos_now
            popup_max = (
                popup_pos_now[0] + popup_size_now[0],
                popup_pos_now[1] + popup_size_now[1],
            )
            popup_dl = imgui.get_window_draw_list()
            draw_smooth_rect_filled(
                popup_dl,
                popup_min,
                popup_max,
                imgui.get_color_u32(_SETTINGS_PANEL_BG),
                unit(16),
                target="surfaces",
            )
            draw_smooth_rect(
                popup_dl,
                popup_min,
                popup_max,
                imgui.get_color_u32(_SETTINGS_DIVIDER),
                unit(16),
                max(1.0, unit(3)),
                target="surfaces",
            )
            opening = self._unified_just_opened
            self._unified_just_opened = False
            close_requested = imgui.is_key_pressed(imgui.Key.KEY_ESCAPE)

            header_start_y = imgui.get_cursor_pos_y()
            header = draw_panel_header(
                self.app.font_manager, self._header_state, "##UnifiedSettingsHeader",
                "Settings", "navigation/settings", label="CONFIG", unit=visual_unit,
                title_font_size=max(14.0, unit(24)), icon_scale=0.68,
                icon_tint=(*theme.palette.text_muted[:3], 0.72),
                close_id="##UnifiedSettingsHeaderClose",
            )
            close_requested = header.closed or close_requested

            header_h = unit(87)
            imgui.set_cursor_pos_y(header_start_y + max(0.0, header_h - unit(3),
                                                       header.title_rect[3] + unit(6)))
            if close_requested:
                close_requested = True
            line_y = imgui.get_cursor_screen_pos()[1]
            dl = imgui.get_window_draw_list()
            line_x = imgui.get_window_pos()[0] + unit(3)
            line_w = imgui.get_window_size()[0] - unit(6)
            dl.add_line(
                (line_x, line_y),
                (line_x + line_w, line_y),
                imgui.get_color_u32(_SETTINGS_DIVIDER),
                max(1.0, unit(3.0)),
            )
            imgui.dummy((0.0, unit(15)))
            proofreading = self.app.__dict__.get("translation_workbench")
            if proofreading is not None and proofreading.enabled and not proofreading.visible:
                proofreading.draw_settings_locator()
            self._draw_settings_toolbar(unit)
            imgui.dummy((0.0, unit(10)))

            body_h = max(px(1), imgui.get_content_region_avail()[1])
            body_w = max(px(1), imgui.get_content_region_avail()[0])
            narrow_navigation = self._unified_compact_navigation(body_w, unit)
            resize_hovered = resize_active = False
            resize_min = resize_max = (0.0, 0.0)
            sidebar_w, sidebar_min_w, sidebar_max_w = self._unified_sidebar_geometry(body_w, unit)
            self._unified_sidebar_width = sidebar_w
            self._unified_sidebar_limits = (sidebar_min_w, sidebar_max_w)
            imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, unit(18))
            imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, 0.0)
            imgui.push_style_color(imgui.Col.CHILD_BG, (0.0, 0.0, 0.0, 0.0))
            imgui.push_style_color(imgui.Col.BORDER, _SETTINGS_DIVIDER)
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (unit(10), unit(16)))
            sidebar_flags = imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING
            if imgui.begin_child("##UnifiedSettingsCategories", (sidebar_w, body_h), sidebar_flags):
                sidebar_min = imgui.get_window_pos()
                sidebar_size = imgui.get_window_size()
                sidebar_max = (sidebar_min[0] + sidebar_size[0], sidebar_min[1] + sidebar_size[1])
                sidebar_dl = imgui.get_window_draw_list()
                draw_settings_surface(
                    sidebar_dl, sidebar_min, sidebar_max, radius=unit(18),
                    fill=_SETTINGS_SIDEBAR_BG, edge=_SETTINGS_DIVIDER,
                    thickness=max(1.0, unit(3)), target="surfaces",
                )
                if self._customization_restore_scroll is not None:
                    imgui.set_scroll_y(self._customization_restore_scroll[1])
                self._draw_unified_category_list(unit, compact=narrow_navigation)
                self._unified_navigation_scroll = imgui.get_scroll_y()
            imgui.end_child()
            imgui.pop_style_var()
            imgui.pop_style_color(2)
            imgui.pop_style_var(2)

            # Keep resizing outside the category scrollbar's hit region.
            imgui.same_line(0, 0.0)
            if narrow_navigation:
                imgui.dummy((max(10.0, unit(_SETTINGS_SIDEBAR_SPLITTER_WIDTH)), body_h))
            else:
                resize_hovered, resize_active, resize_min, resize_max = self._draw_unified_sidebar_resize_handle(
                    body_h, body_w, sidebar_w, sidebar_min_w, sidebar_max_w, unit,
                )
            imgui.same_line(0, unit(_SETTINGS_SIDEBAR_CONTENT_GAP))
            imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, unit(2))
            imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, 0.0)
            imgui.push_style_color(imgui.Col.CHILD_BG, _SETTINGS_PANEL_BG)
            content_scroll_scope = push_scrollbar(_SETTINGS_PANEL_BG)
            content_window_flags = (
                imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
                if self._unified_category == "history"
                else imgui.WindowFlags.ALWAYS_VERTICAL_SCROLLBAR
            )
            if imgui.begin_child(
                "##UnifiedSettingsContent",
                (0.0, body_h),
                imgui.ChildFlags.NONE,
                content_window_flags,
            ):
                if self._customization_restore_scroll is not None:
                    imgui.set_scroll_y(self._customization_restore_scroll[0])
                    self._customization_restore_scroll = None
                # Asset manager content uses a framed, scrollable body plate.
                # Reuse that treatment and the SVG's asymmetric content inset
                # instead of drawing settings rows directly on the shell. The
                # outer child owns scrolling so its bar stays on the settings
                # panel edge rather than following this inset card.
                content_available = max(1.0, imgui.get_content_region_avail()[0])
                if self._unified_category == "account" and not self._unified_search.strip():
                    account_left_inset = 12 if narrow_navigation else _SETTINGS_ACCOUNT_LEFT_INSET
                    account_right_inset = 12 if narrow_navigation else _SETTINGS_ACCOUNT_RIGHT_INSET
                    card_w = max(
                        unit(1),
                        content_available
                        - unit(
                            account_left_inset + account_right_inset
                        ),
                    )
                    # Account reference art uses one signed-out card or two
                    # signed-in cards on the page, so it must not be nested in
                    # the generic settings card. A three-column table supplies
                    # the same asymmetric page insets while allowing the outer
                    # content child to retain ownership of scrolling.
                    imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (0.0, 0.0))
                    if imgui.begin_table(
                        "##UnifiedAccountLayout",
                        3,
                        imgui.TableFlags.SIZING_FIXED_FIT,
                    ):
                        imgui.table_setup_column(
                            "##AccountLeftInset",
                            imgui.TableColumnFlags.WIDTH_FIXED,
                            unit(account_left_inset),
                        )
                        imgui.table_setup_column(
                            "##AccountContent",
                            imgui.TableColumnFlags.WIDTH_STRETCH,
                            card_w,
                        )
                        imgui.table_setup_column(
                            "##AccountRightInset",
                            imgui.TableColumnFlags.WIDTH_FIXED,
                            unit(account_right_inset),
                        )
                        imgui.table_next_column()
                        imgui.dummy((unit(account_left_inset), 1.0))
                        imgui.table_next_column()
                        self._unified_unit = unit
                        self._account_center.draw(unit)
                        self._unified_unit = None
                        # Wallet, plan and server links scroll the page to their section once.
                        scroll = self._account_center.take_scroll_target()
                        if scroll is not None:
                            imgui.set_scroll_from_pos_y(scroll - imgui.get_window_pos()[1] - unit(12), 0.0)
                        imgui.table_next_column()
                        imgui.dummy((unit(account_right_inset), 1.0))
                        imgui.end_table()
                    imgui.pop_style_var()
                else:
                    detail_inset = 12.0 if narrow_navigation else _SETTINGS_DETAIL_LEFT_INSET
                    card_w = max(
                        unit(1),
                        content_available
                        - unit(detail_inset * 2.0),
                    )
                    # Detailed pages use the same asymmetric content insets as
                    # Account Center. Each setting draws its own card, so the
                    # page itself stays unframed and avoids nested card edges.
                    imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (0.0, 0.0))
                    if imgui.begin_table(
                        "##UnifiedSettingsLayout",
                        3,
                        imgui.TableFlags.SIZING_FIXED_FIT,
                    ):
                        imgui.table_setup_column(
                            "##SettingsLeftInset",
                            imgui.TableColumnFlags.WIDTH_FIXED,
                            unit(detail_inset),
                        )
                        imgui.table_setup_column(
                            "##SettingsContent",
                            imgui.TableColumnFlags.WIDTH_STRETCH,
                            card_w,
                        )
                        imgui.table_setup_column(
                            "##SettingsRightInset",
                            imgui.TableColumnFlags.WIDTH_FIXED,
                            unit(detail_inset),
                        )
                        imgui.table_next_column()
                        imgui.dummy((unit(detail_inset), 1.0))
                        imgui.table_next_column()
                        body_scope = push_panel_body()
                        imgui.dummy((0.0, unit(10)))
                        self._unified_unit = unit
                        self._unified_heading_count = 0
                        if narrow_navigation:
                            self._draw_unified_subpage_navigation(unit)
                        self._draw_unified_category_content()
                        self._unified_unit = None
                        body_scope.pop()
                        imgui.table_next_column()
                        imgui.dummy((unit(detail_inset), 1.0))
                        imgui.end_table()
                    imgui.pop_style_var()
                imgui.dummy((0.0, unit(16)))
                self._unified_content_scroll = imgui.get_scroll_y()
            imgui.end_child()
            content_scroll_scope.pop()
            imgui.pop_style_color()
            imgui.pop_style_var(2)

            self._draw_unified_sidebar_resize_highlight(
                resize_min,
                resize_max,
                resize_hovered,
                resize_active,
                unit,
            )

            # Rows have their own ID stacks. Open and draw the sound browser
            # together here, as a child popup of the settings modal.
            if self.__dict__.get("_audio_selection_requested", False):
                self._audio_selection_requested = False
                imgui.open_popup("##VoiceSelection")
            audio_popup_open = imgui.is_popup_open("##VoiceSelection")
            self.draw_audio_selection()
            if self._provider_popup_requested:
                self._provider_popup_requested = False
                imgui.open_popup("##AgentProviderSettings")
            provider_popup_open = imgui.is_popup_open("##AgentProviderSettings")
            self._draw_agent_provider_popup(self._get_agent_config())
            if provider_popup_open:
                close_requested = False

            mouse_pos = imgui.get_mouse_pos()
            clicked_outside = (
                not opening
                and not audio_popup_open
                and not provider_popup_open
                and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                and not (
                    popup_pos_now[0] <= mouse_pos[0] <= popup_pos_now[0] + popup_size_now[0]
                    and popup_pos_now[1] <= mouse_pos[1] <= popup_pos_now[1] + popup_size_now[1]
                )
            )
            if clicked_outside:
                close_requested = True

            if self._unified_category == "history":
                self._history_window.open()
                self._unified_category = "account"
                close_requested = True
            if self._update_handoff_requested:
                # The update modal is a root popup; settings re-opening itself at the root would replace it.
                self._update_handoff_requested = False
                self.app.update_window.open()
                close_requested = True
            if proofreading is not None and proofreading.enabled:
                close_requested = close_requested or proofreading.visible
            if close_requested:
                self._unified_open = False
                imgui.close_current_popup()
            imgui.end_popup()

        imgui.pop_style_color(2)
        imgui.pop_style_var(3)



    @staticmethod
    def _unified_compact_navigation(body_w: float, unit: Callable[[float], float]) -> bool:
        reserved_w = max(10.0, unit(_SETTINGS_SIDEBAR_SPLITTER_WIDTH)) + unit(_SETTINGS_SIDEBAR_CONTENT_GAP)
        return body_w < unit(_SETTINGS_SIDEBAR_MIN_DESIGN_WIDTH + _SETTINGS_CONTENT_MIN_DESIGN_WIDTH) + reserved_w

    def _unified_sidebar_geometry(self, body_w: float, unit: Callable[[float], float]) -> tuple[float, float, float]:
        """Resolve the draggable category width while protecting the content area."""
        if self._unified_compact_navigation(body_w, unit):
            width = min(max(42.0, unit(76)), body_w * 0.24)
            return width, width, width
        reserved_w = max(10.0, unit(_SETTINGS_SIDEBAR_SPLITTER_WIDTH)) + unit(
            _SETTINGS_SIDEBAR_CONTENT_GAP
        )
        min_w = max(
            unit(_SETTINGS_SIDEBAR_MIN_DESIGN_WIDTH),
            body_w * _SETTINGS_SIDEBAR_MIN_RATIO,
        )
        max_w = min(
            unit(_SETTINGS_SIDEBAR_MAX_DESIGN_WIDTH),
            body_w * _SETTINGS_SIDEBAR_MAX_RATIO,
            body_w - unit(_SETTINGS_CONTENT_MIN_DESIGN_WIDTH) - reserved_w,
        )
        max_w = max(min_w, max_w)
        if self._unified_sidebar_ratio is None:
            preferred = max(
                unit(_SETTINGS_SIDEBAR_DEFAULT_DESIGN_WIDTH),
                body_w * _SETTINGS_SIDEBAR_DEFAULT_RATIO,
            )
        else:
            preferred = body_w * self._unified_sidebar_ratio
        width = min(max(preferred, min_w), max_w)
        return width, min_w, max_w

    def _set_unified_sidebar_width(
        self,
        width: float,
        body_w: float,
        min_w: float,
        max_w: float,
    ) -> float:
        width = min(max(float(width), min_w), max_w)
        self._unified_sidebar_ratio = width / max(1.0, body_w)
        self._unified_sidebar_width = width
        return width

    def _draw_unified_sidebar_resize_handle(
        self,
        body_h: float,
        body_w: float,
        sidebar_w: float,
        min_w: float,
        max_w: float,
        unit,
    ) -> tuple[bool, bool, tuple[float, float], tuple[float, float]]:
        """Draw the dedicated splitter lane between category and content children."""
        handle_w = max(10.0, unit(_SETTINGS_SIDEBAR_SPLITTER_WIDTH))
        imgui.invisible_button(
            "##UnifiedSettingsSidebarResize",
            (handle_w, max(1.0, body_h)),
        )
        handle_min = tuple(imgui.get_item_rect_min())
        handle_max = tuple(imgui.get_item_rect_max())
        hovered = imgui.is_item_hovered()
        active = imgui.is_item_active()
        if hovered or active:
            imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_EW)
        if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
            delta_x = float(getattr(imgui.get_io(), "mouse_delta", (0.0, 0.0))[0])
            self._set_unified_sidebar_width(
                sidebar_w + delta_x,
                body_w,
                min_w,
                max_w,
            )
        return hovered, active, handle_min, handle_max

    @staticmethod
    def _draw_unified_sidebar_resize_highlight(
        handle_min,
        handle_max,
        hovered: bool,
        active: bool,
        unit,
    ) -> None:
        if hovered or active:
            palette = get_theme().palette
            color = palette.accent_active if active else palette.accent_hovered
            vertical_inset = unit(18.0)
            line_x = (handle_min[0] + handle_max[0]) * 0.5
            imgui.get_window_draw_list().add_line(
                (line_x, handle_min[1] + vertical_inset),
                (line_x, handle_max[1] - vertical_inset),
                imgui.get_color_u32(color),
                3.0 if active else 2.0,
            )

    def _unified_category_label(self) -> str:
        return next(
            (label for key, label, _description in _SETTINGS_CATEGORIES if key == self._unified_category),
            "Settings",
        )

    def _draw_unified_category_list(self, unit: Callable[[float], float], *, compact: bool = False) -> None:
        if compact:
            self._draw_unified_navigation_rows(unit, compact=True)
            return
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, unit(10)))

        # The supplied category artwork uses a 507 x 70 search capsule at
        # design y=30.  Resolve its vertical padding from the live font so the
        # frame remains exactly 70 design units at every Studio/UI scale.
        self.app.font_manager.push_h4_font(max(10.0, unit(20)))
        search_h = unit(70)
        search_pad_y = max(0.0, (search_h - imgui.get_text_line_height()) * 0.5)
        search_scope = push_text_input()
        imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, unit(35))
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (unit(76), search_pad_y))
        imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
        imgui.push_style_color(imgui.Col.FRAME_BG, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.FRAME_BG_HOVERED, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.FRAME_BG_ACTIVE, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.TEXT, _SETTINGS_CATEGORY_GROUP)
        imgui.push_style_color(imgui.Col.TEXT_DISABLED, _SETTINGS_CATEGORY_GROUP)
        search_width = max(1.0, imgui.get_content_region_avail()[0])
        search_origin = imgui.get_cursor_screen_pos()
        search_dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(
            search_dl,
            search_origin,
            (search_origin[0] + search_width, search_origin[1] + search_h),
            imgui.get_color_u32(_SETTINGS_PANEL_BG),
            unit(35),
            target="controls",
        )
        imgui.set_next_item_width(search_width)
        changed, query = imgui.input_text_with_hint(
            "##UnifiedSettingsSearch",
            _T("Search settings"),
            self._unified_search,
        )
        search_min = imgui.get_item_rect_min()
        search_max = imgui.get_item_rect_max()
        search_inset = unit(4)
        draw_smooth_rect(
            search_dl,
            (search_min[0] + search_inset, search_min[1] + search_inset),
            (search_max[0] - search_inset, search_max[1] - search_inset),
            imgui.get_color_u32((1.0, 1.0, 1.0, 0.2)),
            max(0.0, unit(31)),
            max(1.0, unit(2)),
            target="controls",
        )
        search_icon_size = unit(29)
        search_icon_x = search_min[0] + unit(15)
        draw_centered_icon(
            search_dl,
            (search_icon_x, search_min[1]),
            (search_icon_x + search_icon_size, search_max[1]),
            _SETTINGS_SEARCH_ICON,
            (search_icon_size, search_icon_size),
            _SETTINGS_SEARCH_ICON_TINT,
        )
        imgui.pop_style_color(5)
        imgui.pop_style_var(3)
        search_scope.pop()
        self.app.font_manager.pop_font()
        if changed:
            self._unified_search = query
        imgui.dummy((0.0, unit(14)))
        self._draw_unified_navigation_rows(unit, compact=False)
        imgui.pop_style_var()

    def _draw_unified_navigation_rows(self, unit: Callable[[float], float], *, compact: bool) -> None:
        # Keep the parent/child rhythm legible at the compact end of the
        # responsive range. A child list is a visual subgroup, not another
        # wrapped button in the parent stack.
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, unit(5)))
        for label, categories in self._visible_settings_category_groups():
            default = categories[0][0]
            primary = _SETTINGS_PRIMARY_IDS.get(default, default)
            active = self._unified_category in {key for key, _label, _description in categories}
            if self._draw_settings_nav_row(primary, label, active, unit, compact=compact, primary=True):
                self._select_settings_category(self._unified_category if active else default)
                active = True
            if active and len(categories) > 1 and not compact:
                imgui.dummy((0.0, unit(8)))
                for key, name, _description in categories:
                    if self._draw_settings_nav_row(key, name, key == self._unified_category, unit,
                                                   compact=False, primary=False):
                        self._select_settings_category(key)
                imgui.dummy((0.0, unit(6)))
        imgui.pop_style_var()

    def _draw_settings_nav_row(
        self, key: str, label: str, selected: bool, unit: Callable[[float], float],
        *, compact: bool, primary: bool,
    ) -> bool:
        row_h = max(48.0, unit(80)) if primary else max(42.0, unit(70))
        row_w = max(1.0, imgui.get_content_region_avail()[0])
        prefix = "UnifiedCategory" if primary else "UnifiedSubpage"
        clicked = CustomWidgets.invisible_button(
            f"##{prefix}_{key}", (row_w, row_h), sound_key="switch",
            flags=imgui.ButtonFlags.ENABLE_NAV,
        )
        pmin, pmax = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        # Keep the selected child label neutral white.  The parent category
        # still uses the accent to preserve the hierarchy, while the child
        # relies on its neutral selected surface and inset edge for state.
        # Selected labels use the same white selected-label ink at both
        # hierarchy levels.  The secondary row communicates selection through
        # its neutral surface and inset edge, so it must not fall back to the
        # theme's muted/accent text color.
        foreground = (
            _SETTINGS_CATEGORY_ACTIVE if selected else
            _SETTINGS_TEXT if hovered else _SETTINGS_CATEGORY_MUTED
        )
        dl = imgui.get_window_draw_list()
        theme = get_theme()
        draw_settings_selection(
            dl, pmin, pmax, selected=selected, hovered=hovered,
            radius=min(unit(12), theme.radius.control), inset=unit(3),
            inner_radius=min(unit(9), theme.radius.control_inner), thickness=max(1.0, unit(2)),
            background=_SETTINGS_SIDEBAR_BG,
            accent=_SETTINGS_ACCENT if primary else _SETTINGS_HOVER, hover=_SETTINGS_HOVER,
        )
        if primary:
            icon_size = max(16.0, unit(29))
            icon_x = (pmin[0] + pmax[0] - icon_size) * 0.5 if compact else pmin[0] + unit(15)
            draw_centered_icon(
                dl, (icon_x, pmin[1]), (icon_x + icon_size, pmax[1]),
                _SETTINGS_CATEGORY_ICONS[key], (icon_size, icon_size), foreground,
            )
            if key == "updates" and self.app.update_window.pending_dot:
                draw_update_dot(dl, (icon_x + icon_size - unit(2), pmin[1] + (pmax[1] - pmin[1] - icon_size) * 0.5 + unit(3)),
                                max(3.0, unit(6)), update_presentation_colors(), _SETTINGS_SIDEBAR_BG)
        if not compact:
            self.app.font_manager.push_h3_font(max(12.0, unit(23 if primary else 21)))
            draw_ellipsized_text(
                dl, (pmin[0] + unit(62 if primary else 38), pmin[1]),
                (pmax[0] - unit(12), pmax[1]), _T(label), foreground, (0.0, 0.5),
            )
            self.app.font_manager.pop_font()
        if hovered:
            request_item_tooltip(_T(label))
        return clicked

    def _select_settings_category(self, category: str) -> None:
        self._unified_category = category
        self._unified_search = ""
        self._settings_focus_key = self._settings_highlight_key = ""

    def _draw_unified_subpage_navigation(self, unit: Callable[[float], float]) -> None:
        if self._unified_search.strip():
            return
        categories = next((items for _label, items in _SETTINGS_CATEGORY_GROUPS
                           if any(key == self._unified_category for key, _name, _hint in items)), ())
        if len(categories) < 2:
            return
        self.app.font_manager.push_h4_font(max(11.0, unit(20)))
        changed, category = draw_settings_choices(
            "UnifiedSubpage", self._unified_category, categories,
            max(1.0, imgui.get_content_region_avail()[0]), unit=unit(1),
        )
        self.app.font_manager.pop_font()
        if changed:
            self._select_settings_category(category)
        imgui.dummy((0.0, unit(18)))

    def _set_settings_show_descriptions(self, enabled: bool) -> None:
        pref = get_pref()
        previous = pref.settings_show_descriptions
        if previous == enabled:
            return
        pref.settings_show_descriptions = enabled
        try:
            if "FINISHED" not in bpy.ops.wm.save_userpref():
                raise RuntimeError("Could not save settings explanations")
        except Exception:
            pref.settings_show_descriptions = previous
            logger.exception("Cannot save settings explanations")
            self.app.push_error_message(_T("Could not save settings explanations. Please try again."))

    def _draw_settings_toolbar(self, unit: Callable[[float], float]) -> None:
        self.app.font_manager.push_h4_font(max(11.0, unit(20)))
        label = _T("Detailed Mode")
        available = max(1.0, imgui.get_content_region_avail()[0])
        control_width = imgui.calc_text_size(label)[0] + imgui.get_frame_height() + unit(18)
        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (unit(8), unit(4)))
        if imgui.begin_table("##UnifiedSettingsToolbar", 2, imgui.TableFlags.SIZING_FIXED_FIT):
            imgui.table_setup_column("##SettingsLocation", imgui.TableColumnFlags.WIDTH_STRETCH)
            imgui.table_setup_column("##SettingsExplanations", imgui.TableColumnFlags.WIDTH_FIXED, control_width)
            imgui.table_next_column()
            if self._unified_compact_navigation(available, unit):
                scope = push_text_input()
                imgui.set_next_item_width(-1.0)
                changed, query = imgui.input_text_with_hint("##UnifiedSettingsSearch", _T("Search settings"), self._unified_search)
                scope.pop()
                if changed:
                    self._unified_search = query
            else:
                group_label = next((name for name, categories in _SETTINGS_CATEGORY_GROUPS
                                    if any(key == self._unified_category for key, _label, _hint in categories)), "Settings")
                page_label = self._unified_category_label()
                title = _T(group_label) if group_label == page_label else _T(group_label) + " / " + _T(page_label)
                if self._unified_search.strip():
                    title = _T("Search results")
                pos = imgui.get_cursor_screen_pos()
                draw_ellipsized_text(imgui.get_window_draw_list(), pos,
                    (pos[0] + imgui.get_content_region_avail()[0], pos[1] + imgui.get_frame_height()),
                    title, _SETTINGS_MUTED, (0.0, 0.5))
                imgui.dummy((0.0, imgui.get_frame_height()))
            imgui.table_next_column()
            changed, enabled = CustomWidgets.bool_toggle(
                "##settings_show_descriptions", get_pref().settings_show_descriptions, text=label, sound_key="switch",
            )
            if changed:
                def save(_context: bpy.types.Context) -> None:
                    self._set_settings_show_descriptions(enabled)
                self.app.schedule_action(save)
            imgui.end_table()
        imgui.pop_style_var()
        self.app.font_manager.pop_font()

    @staticmethod
    def account_menu_groups() -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
        """Share the settings directory without inheriting an active search."""
        return tuple((label, tuple((key, name) for key, name, _description in categories))
                     for label, categories in _SETTINGS_CATEGORY_GROUPS)

    @staticmethod
    def account_menu_icon(category: str) -> str:
        """Reuse each Settings Center icon in the account shortcut menu."""
        return _SETTINGS_CATEGORY_ICONS[category]

    def _visible_settings_category_groups(self):
        # Search results span all rows; category navigation stays stable.
        return _SETTINGS_CATEGORY_GROUPS

    @staticmethod
    def _settings_category_matches(category, group_label: str, query: str) -> bool:
        key, label, description = category
        source_terms = (
            group_label,
            label,
            description,
            *_SETTINGS_SEARCH_TERMS.get(key, ()),
        )
        translated_terms = tuple(_T(term) for term in source_terms)
        return query in " ".join((*source_terms, *translated_terms)).casefold()

    def _draw_unified_category_content(self) -> None:
        if self._unified_search.strip():
            self._draw_settings_search_results()
            return
        category = self._unified_category
        renderer = getattr(self, f"_draw_settings_{category}", None)
        if renderer is None:
            imgui.text_disabled(_T("No settings in this category"))
            return
        renderer()

    def _draw_settings_search_results(self) -> None:
        """Every page's matching rows, drawn whole and grouped by page, so they can be changed right here.

        A page draws through its own renderer while ``_search_render`` is set:
        its headings wait until a row under them matches, and a heading that
        matches shows every row under it. Pages drawn by their own components
        (account, model services, recognition) appear as an Open line instead.
        """
        query = self._unified_search.strip().casefold()
        self._draw_settings_heading("Search results", "Change settings here, or open their page.")
        found = False
        group_of = {key: group for group, entries in _SETTINGS_CATEGORY_GROUPS for key, _label, _description in entries}
        self._search_open_request = None
        for category, label, description in _SETTINGS_CATEGORIES:
            group = group_of.get(category, label)
            page = _T(label) if group == label else _T(group) + " › " + _T(label)
            renderer = getattr(self, f"_draw_settings_{category}", None)
            drawn = 0
            if renderer is not None and category not in _SEARCH_MIRRORS:
                self._search_render = _SearchRender(category, page)
                imgui.push_id("search:" + category)
                try:
                    renderer()
                finally:
                    imgui.pop_id()
                    drawn, self._search_render = self._search_render.rows, None
            if not drawn:
                terms = " ".join((label, description, _T(label), _T(description),
                                  *_SETTINGS_SEARCH_TERMS.get(category, ()))).casefold()
                if category in _SEARCH_MIRRORS or query not in terms:
                    continue
                self._draw_search_header(category, page, "")
            found = True
        request, self._search_open_request = self._search_open_request, None
        if request is not None:
            self._open_search_result(*request)
        if not found:
            imgui.text_wrapped(_T("No matching settings"))

    def _draw_search_header(self, category: str, page: str, row_id: str, section: str = "") -> None:
        """Where the next rows live, and Open to go there; drawn before the first matching row."""
        unit = self._unified_unit or (lambda value: float(value))
        imgui.dummy((0.0, unit(14)))
        left, top = imgui.get_cursor_screen_pos()
        width = max(1.0, imgui.get_content_region_avail()[0])
        height = max(24.0, unit(40))
        title = page if not section or _T(section) == page.rsplit(" › ", 1)[-1] else page + " · " + _T(section)
        label = _T("Open") + " ›"
        button = imgui.calc_text_size(label)[0] + unit(28)
        draw_ellipsized_text(imgui.get_window_draw_list(), (left, top), (left + width - button - unit(12), top + height),
                             title, _SETTINGS_MUTED, (0.0, .5))
        imgui.set_cursor_screen_pos((left + width - button, top))
        if CustomWidgets.button(label + "##SearchOpen:" + category + ":" + section, (button, height)):
            self._search_open_request = (category, row_id)
        imgui.set_cursor_screen_pos((left, top + height + unit(6)))

    def _open_search_result(self, category: str, key: str) -> None:
        """Leave the results for ``category`` and scroll to the row ``key`` (its page top when empty)."""
        self._unified_category = category
        self._unified_search = ""
        self._settings_focus_key = key
        self._settings_highlight_key = key
        # Reveal only the disclosure that owns this row before scrolling.
        section = ({
            "dev_api_base_url": "development_endpoints",
            "use_tripo_staging": "development_endpoints",
            "dev_tripo_api_base_url": "development_endpoints",
            "dev_tripo_token": "development_endpoints",
        }.get(key) if category == "advanced" else None)
        if category == "generation" and key in {"optimizer", "recognition", "ocr", "scene_analysis", "training",
                                                "prompt_reverse", "background_removal"}:
            section = "model_purposes"
        if section is not None:
            self._unified_advanced_sections[section] = True

    def _search_row_matches(self, row_id: str, label: str, description: str) -> bool:
        """Outside search every row draws; in the results a matching row first brings its header."""
        if self._search_render is None:
            return self._settings_matches(label, description)
        if not self._settings_matches(label, description):
            return False
        search = self._search_render
        if search.shown != search.section:
            search.shown = search.section
            self._draw_search_header(search.category, search.page, row_id, search.section)
        search.rows += 1
        return True

    def _settings_matches(self, label: str, description: str = "") -> bool:
        query = self._unified_search.strip().casefold()
        if not query:
            return True
        search = self._search_render
        if search is not None and search.section_match:
            return True
        owner = search.category if search is not None else self._unified_category
        category = next(
            (item for item in _SETTINGS_CATEGORIES if item[0] == owner),
            None,
        )
        if category is not None:
            _key, category_label, category_description = category
            category_terms = (
                category_label,
                category_description,
                _T(category_label),
                _T(category_description),
            )
            if query in " ".join(category_terms).casefold():
                return True
        terms = (label, description, _T(label), _T(description))
        return query in " ".join(terms).casefold()

    def _settings_density(self) -> str:
        return self._settings_layout_density or get_pref().settings_density

    def _settings_compact_density(self) -> bool:
        return self._settings_density() == "COMPACT"

    def _settings_item_padding(self) -> tuple[float, float]:
        unit = self._unified_unit or (lambda value: float(value))
        # Include the painted border in both measurement and child layout.
        # A narrower rendered copy can wrap one line beyond a premeasured row.
        border = max(1.0, unit(3))
        if self._settings_compact_density():
            return max(10.0, unit(16)) + border, max(8.0, unit(10)) + border
        if self._settings_density() == "STANDARD":
            return max(11.0, unit(20)) + border, max(9.0, unit(14)) + border
        return max(12.0, unit(24)) + border, max(10.0, unit(18)) + border

    def _settings_row_description(self, row_id: str, description: str, *, essential: bool = False) -> str:
        if (essential or get_pref().settings_show_descriptions or self._unified_category == "safety"
                or row_id in _SETTINGS_ESSENTIAL_ROWS
                or row_id.startswith(("official_model_", "generation_default_", "runtime_"))):
            return description
        return ""

    def _draw_settings_heading(self, title: str, description: str = "") -> None:
        search = self._search_render
        if search is not None:
            # In search results a heading only names the matching rows under it.
            query = self._unified_search.strip().casefold()
            search.section = title
            search.section_match = bool(query) and query in " ".join(
                (title, description, _T(title), _T(description))).casefold()
            return
        unit = self._unified_unit or (lambda value: float(value))
        is_page_heading = self._unified_heading_count == 0
        compact = self._settings_compact_density()
        if not is_page_heading:
            imgui.dummy((0.0, unit(12 if compact else 20)))
        if is_page_heading:
            self.app.font_manager.push_h1_font(max(18.0, unit(32)))
        else:
            self.app.font_manager.push_h2_font(max(15.0, unit(24)))
        imgui.text(_T(title))
        self.app.font_manager.pop_font()
        if description and (get_pref().settings_show_descriptions or title in _SETTINGS_ESSENTIAL_HEADINGS):
            self.app.font_manager.push_h4_font(
                max(11.0, unit(20 if is_page_heading else 18))
            )
            imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + imgui.get_content_region_avail()[0])
            imgui.text_colored(_SETTINGS_MUTED, _T(description))
            imgui.pop_text_wrap_pos()
            self.app.font_manager.pop_font()
        self._unified_heading_count += 1
        if compact:
            imgui.dummy((0.0, unit(24 if is_page_heading else 10)))
        else:
            imgui.dummy((0.0, unit(36 if is_page_heading else 18)))

    def _begin_settings_item(self, row_id: str, height: float) -> bool:
        unit = self._unified_unit or (lambda value: float(value))
        compact = self._settings_compact_density()
        if row_id == self._settings_focus_key:
            imgui.set_scroll_from_pos_y(imgui.get_cursor_pos_y() - imgui.get_scroll_y(), 0.25)
            self._settings_focus_key = ""
        padding = self._settings_item_padding()
        # ``begin_child`` only knows ImGui's circular rounding.  Paint the
        # setting card through the shared path first, then keep the child as a
        # transparent layout/clip container.  This is what lets Corner
        # Smoothing reach every settings card, including rows whose content is
        # a native input or a custom dropdown.
        card_min = imgui.get_cursor_screen_pos()
        card_width = max(1.0, imgui.get_content_region_avail()[0])
        card_max = (card_min[0] + card_width, card_min[1] + max(1.0, float(height)))
        card_rounding = min(
            max(1.0, float(height)) * 0.5,
            max(unit(14 if compact else 18), get_theme().radius.card),
        )
        card_dl = imgui.get_window_draw_list()
        draw_settings_surface(
            card_dl, card_min, card_max, radius=card_rounding,
            fill=_SETTINGS_SIDEBAR_BG,
            edge=_SETTINGS_ACCENT if row_id == self._settings_highlight_key else _SETTINGS_DIVIDER,
            thickness=max(1.0, unit(3)), target="controls",
        )
        imgui.push_id(row_id)
        imgui.push_style_var(
            imgui.StyleVar.CHILD_ROUNDING,
            0.0,
        )
        # The shared padding already includes the painted border width.
        imgui.push_style_var(imgui.StyleVar.CHILD_BORDER_SIZE, 0.0)
        imgui.push_style_var(
            imgui.StyleVar.WINDOW_PADDING,
            padding,
        )
        imgui.push_style_color(imgui.Col.CHILD_BG, (0.0, 0.0, 0.0, 0.0))
        imgui.push_style_color(imgui.Col.BORDER, (0.0, 0.0, 0.0, 0.0))
        return imgui.begin_child(
            "##UnifiedSettingsItem",
            (0.0, height),
            imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
            imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
        )

    def _end_settings_item(self) -> None:
        unit = self._unified_unit or (lambda value: float(value))
        imgui.end_child()
        imgui.pop_style_color(2)
        imgui.pop_style_var(3)
        imgui.pop_id()
        imgui.dummy(
            (0.0, unit(7 if self._settings_compact_density() else 12))
        )

    def _draw_settings_item_copy(
        self,
        label: str,
        description: str,
        wrap_width: float,
        *,
        available_height: float | None = None,
    ) -> None:
        unit = self._unified_unit or (lambda value: float(value))
        label_text = _T(label)
        description_text = _T(description) if description else ""
        wrap_width = max(1.0, wrap_width)
        text_height = self._settings_item_copy_height(
            label,
            description,
            wrap_width,
        )

        if available_height is not None:
            top_offset = max(0.0, (available_height - text_height) * 0.5)
            imgui.set_cursor_pos_y(imgui.get_cursor_pos_y() + top_offset)

        start_x = imgui.get_cursor_pos_x()
        self.app.font_manager.push_h3_font(max(12.0, unit(24)))
        imgui.push_text_wrap_pos(start_x + wrap_width)
        imgui.text(label_text)
        if type(label_text) is not str:
            record_translation_item(label_text)
        imgui.pop_text_wrap_pos()
        self.app.font_manager.pop_font()
        if description_text:
            self.app.font_manager.push_h4_font(max(10.0, unit(18)))
            imgui.push_text_wrap_pos(start_x + wrap_width)
            imgui.text_colored(_SETTINGS_MUTED, description_text)
            if type(description_text) is not str:
                record_translation_item(description_text)
            imgui.pop_text_wrap_pos()
            self.app.font_manager.pop_font()

    def _settings_item_copy_height(
        self,
        label: str,
        description: str,
        wrap_width: float,
    ) -> float:
        unit = self._unified_unit or (lambda value: float(value))
        wrap_width = max(1.0, wrap_width)
        self.app.font_manager.push_h3_font(max(12.0, unit(24)))
        height = imgui.calc_text_size(_T(label), wrap_width=wrap_width)[1]
        self.app.font_manager.pop_font()
        if description:
            self.app.font_manager.push_h4_font(max(10.0, unit(18)))
            description_height = imgui.calc_text_size(
                _T(description),
                wrap_width=wrap_width,
            )[1]
            self.app.font_manager.pop_font()
            height += imgui.get_style().item_spacing[1] + description_height
        return height

    @staticmethod
    def _settings_property_default(owner, prop_name: str):
        """Read the declared Blender RNA default without duplicating values here."""
        try:
            prop = owner.bl_rna.properties[prop_name]
        except (AttributeError, KeyError, TypeError):
            return None
        if bool(getattr(prop, "is_array", False)):
            try:
                return tuple(float(value) for value in prop.default_array)
            except (AttributeError, TypeError, ValueError):
                return None
        return getattr(prop, "default", None)

    @staticmethod
    def _settings_pointer_key(owner, prop_name: str) -> str:
        """Return a frame-stable key for a nested Blender RNA property."""
        owner_type = type(owner).__name__
        try:
            owner_pointer = int(owner.as_pointer())
        except (AttributeError, ReferenceError, TypeError, ValueError):
            owner_pointer = id(owner)
        return f"{owner_type}:{owner_pointer:x}:{prop_name}"

    def _draw_settings_reset_button(
        self,
        control_id: str,
        size: float,
    ) -> bool:
        clicked = draw_refresh_icon_button(
            f"##UnifiedReset_{control_id}",
            _SETTINGS_RESET_ICON,
            (size, size),
            tint_col=get_theme().palette.icon_inactive,
            icon_size=size * 0.44,
            sound_key="reset",
        )
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Reset"))
        return clicked

    def _settings_numeric_widths(
        self,
        width: float,
        height: float,
        show_reset: bool,
    ) -> tuple[float, float, float]:
        if not show_reset:
            return width, 0.0, 0.0
        unit = self._unified_unit or (lambda value: float(value))
        reset_size = height
        gap = max(4.0, unit(8))
        drag_width = max(72.0, width - reset_size - gap)
        return drag_width, gap, reset_size

    def _draw_settings_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        draw_control: Callable[[float, float], None],
        *,
        control_width: float = 236.0,
        control_height: float | None = None,
        description_essential: bool = False,
        control_labels: tuple[str, ...] = (),
    ) -> bool:
        """One setting card: copy at the left, the control at the right.

        ``control_labels`` are a segmented control's labels (message ids). The
        control takes the width they need whole from the copy column, which
        wraps; when the copy would get narrower than its minimum the row
        stacks instead.
        """
        if not self._search_row_matches(prop_name, label, description):
            return False
        control_min_width = self._segments_min_width(_T(text) for text in control_labels) if control_labels else 0.0
        unit = self._unified_unit or (lambda value: float(value))
        compact = self._settings_compact_density()
        parent_available = max(1.0, imgui.get_content_region_avail()[0])
        padding_x, _padding_y = self._settings_item_padding()
        gap = max(10.0 if compact else 14.0, unit(16 if compact else 24))
        copy_minimum = 100.0 if compact else 120.0
        needs_stack = control_min_width > 0.0 and (
            parent_available - padding_x * 2.0 - gap - control_min_width < max(copy_minimum, unit(160)))
        if self._settings_column_rows is not None or parent_available < unit(600) or needs_stack:
            return self._draw_full_width_settings_row(
                prop_name, label, description, draw_control,
                control_height=control_height if control_height is not None else unit(44),
                description_essential=description_essential,
            )
        description = self._settings_row_description(prop_name, description, essential=description_essential)
        padding_x, padding_y = self._settings_item_padding()
        available = max(1.0, parent_available - padding_x * 2.0)
        resolved_control_width = self._settings_control_width(available, control_width, control_min_width)
        label_width = max(copy_minimum, available - resolved_control_width - gap)
        resolved_control_height = (
            max(24.0, float(control_height))
            if control_height is not None
            else max(30.0 if compact else 32.0, unit(40 if compact else 44))
        )
        resolved_control_height = max(resolved_control_height, imgui.get_text_line_height() + unit(12))
        copy_height = self._settings_item_copy_height(
            label,
            description,
            label_width,
        )
        card_height = max(
            (64.0 if compact else 82.0) if description else (48.0 if compact else 62.0),
            unit((82 if compact else 112) if description else (64 if compact else 82)),
            max(copy_height, resolved_control_height) + padding_y * 2.0,
        )
        if self._begin_settings_item(prop_name, card_height):
            available = max(1.0, imgui.get_content_region_avail()[0])
            resolved_control_width = self._settings_control_width(available, control_width, control_min_width)
            label_width = max(copy_minimum, available - resolved_control_width - gap)
            content_height = max(1.0, imgui.get_content_region_avail()[1])
            imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (0.0, 0.0))
            if imgui.begin_table(
                "##SettingsItemLayout",
                2,
                imgui.TableFlags.SIZING_FIXED_FIT,
            ):
                imgui.table_setup_column(
                    "##SettingsItemCopy",
                    imgui.TableColumnFlags.WIDTH_STRETCH,
                    label_width,
                )
                imgui.table_setup_column(
                    "##SettingsItemControl",
                    imgui.TableColumnFlags.WIDTH_FIXED,
                    resolved_control_width,
                )
                imgui.table_next_column()
                self._draw_settings_item_copy(
                    label,
                    description,
                    label_width,
                    available_height=content_height,
                )
                imgui.table_next_column()
                imgui.set_cursor_pos_y(
                    imgui.get_cursor_pos_y()
                    + max(0.0, (content_height - resolved_control_height) * 0.5)
                )
                draw_control(resolved_control_width, resolved_control_height)
                imgui.end_table()
            imgui.pop_style_var()
        self._end_settings_item()
        return True

    @staticmethod
    def _segments_min_width(labels) -> float:
        """Width the settings rows' segmented control needs to show every label whole."""
        return segmented_control_min_width(
            segmented_control_style(text_padding=8.0, min_item_width=44.0), [str(text) for text in labels])

    def _settings_control_width(self, available: float, control_width: float, control_min_width: float) -> float:
        """The control column: its design width within the usual share, never below what its labels need."""
        unit = self._unified_unit or (lambda value: float(value))
        compact = self._settings_compact_density()
        if control_width <= 80.0:
            width = max(50.0 if compact else 54.0, unit(control_width))
        else:
            width = min(
                max(unit(control_width), available * (0.30 if compact else 0.32)),
                max(138.0 if compact else 150.0, available * (0.42 if compact else 0.46)),
            )
        return max(width, min(float(control_min_width), available))

    def _draw_full_width_settings_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        draw_control: Callable[[float, float], None],
        *,
        control_height: float | Callable[[float], float],
        description_essential: bool = False,
    ) -> bool:
        if not self._search_row_matches(prop_name, label, description):
            return False
        description = self._settings_row_description(prop_name, description, essential=description_essential)
        row = _SettingsRow(prop_name, label, description, draw_control, control_height)
        if self._settings_column_rows is not None:
            self._settings_column_rows.append(row)
            return True
        copy_height, resolved_control_height = self._measure_full_width_settings_row(
            row, imgui.get_content_region_avail()[0],
        )
        self._render_full_width_settings_row(row, copy_height, resolved_control_height)
        return True

    def _measure_full_width_settings_row(
        self, row: _SettingsRow, width: float,
    ) -> tuple[float, float]:
        padding_x, _padding_y = self._settings_item_padding()
        # Child geometry is snapped to logical pixels by ImGui. Measure the
        # copy and graphical choices against that same (not rounded-up) width.
        content_width = max(1.0, int(width) - padding_x * 2.0)
        copy_height = self._settings_item_copy_height(row.label, row.description, content_width)
        control_height = row.control_height(content_width) if callable(row.control_height) else row.control_height
        return copy_height, max(32.0, control_height, imgui.get_text_line_height() + 12.0)

    def _render_full_width_settings_row(
        self, row: _SettingsRow, copy_height: float, control_height: float,
        *, copy_lane: float | None = None, control_lane: float | None = None,
        minimum_height: float = 0.0,
    ) -> None:
        """Render once inside either a single column or a measured grid row."""
        unit = self._unified_unit or (lambda value: float(value))
        compact = self._settings_compact_density()
        _padding_x, padding_y = self._settings_item_padding()
        copy_lane = copy_height if copy_lane is None else copy_lane
        control_lane = control_height if control_lane is None else control_lane
        gap = max(6.0 if compact else 8.0, unit(10 if compact else 14))
        spacing_after_copy = 0.0 if compact else imgui.get_style().item_spacing[1]
        group_height = copy_lane + spacing_after_copy + gap + control_lane
        card_height = max(
            minimum_height,
            ((104.0 if compact else 128.0) if row.description else (82.0 if compact else 100.0)),
            group_height + padding_y * 2.0,
        )
        if self._begin_settings_item(row.key, card_height):
            available = max(1.0, imgui.get_content_region_avail()[0])
            available_height = max(1.0, imgui.get_content_region_avail()[1])
            group_start_y = imgui.get_cursor_pos_y() + max(
                0.0,
                (available_height - group_height) * 0.5,
            )
            imgui.set_cursor_pos_y(group_start_y)
            self._draw_settings_item_copy(row.label, row.description, available)
            # ``imgui.text`` advances by the global item spacing after its
            # last line. Position the control from the measured copy block so
            # that implicit cursor spacing cannot shift the complete group.
            imgui.set_cursor_pos_y(
                group_start_y + copy_lane + spacing_after_copy + gap
                + max(0.0, (control_lane - control_height) * 0.5)
            )
            row.draw_control(available, control_height)
        self._end_settings_item()

    def _draw_settings_columns(self, table_id: str, *renderers: Callable[[], bool | None]) -> None:
        # A density selector can write the preference during drawing. Keep
        # this group's measurement and paint on one density until next frame.
        previous = self._settings_layout_density
        self._settings_layout_density = self._settings_density()
        try:
            self._draw_settings_column_group(table_id, *renderers)
        finally:
            self._settings_layout_density = previous

    def _draw_settings_column_group(self, table_id: str, *renderers: Callable[[], bool | None]) -> None:
        """Measure each actual grid row, then render its equal-height cards once; search results stay one column."""
        if len(renderers) < 2 or not self._settings_compact_density() or self._search_render is not None:
            for renderer in renderers:
                renderer()
            return

        unit = self._unified_unit or (lambda value: float(value))
        available = max(1.0, imgui.get_content_region_avail()[0])
        gap = max(6.0, unit(8))
        minimum_column_width = max(248.0, unit(330))
        column_count = max(
            1,
            min(
                len(renderers),
                int((available + gap) // (minimum_column_width + gap)),
            ),
        )
        if column_count < 2:
            for renderer in renderers:
                renderer()
            return

        rows: list[_SettingsRow] = []
        previous = self._settings_column_rows
        self._settings_column_rows = rows
        try:
            for renderer in renderers:
                renderer()
        finally:
            self._settings_column_rows = previous
        if not rows:
            return

        imgui.push_style_var(imgui.StyleVar.CELL_PADDING, (gap * 0.5, 0.0))
        if imgui.begin_table(
            f"##UnifiedSettingsColumns_{table_id}",
            column_count,
            imgui.TableFlags.SIZING_STRETCH_SAME,
        ):
            for index in range(column_count):
                imgui.table_setup_column(
                    f"##Column_{index}",
                    imgui.TableColumnFlags.WIDTH_STRETCH,
                )
            for first in range(0, len(rows), column_count):
                row_items = rows[first:first + column_count]
                imgui.table_next_row()
                sizes: list[tuple[float, float]] = []
                for column, row in enumerate(row_items):
                    imgui.table_set_column_index(column)
                    sizes.append(self._measure_full_width_settings_row(
                        row, imgui.get_content_region_avail()[0],
                    ))
                copy_lane = max(size[0] for size in sizes)
                control_lane = max(size[1] for size in sizes)
                minimum_height = 104.0 if any(row.description for row in row_items) else 82.0
                for column, (row, (copy_height, control_height)) in enumerate(zip(row_items, sizes)):
                    imgui.table_set_column_index(column)
                    self._render_full_width_settings_row(
                        row, copy_height, control_height,
                        copy_lane=copy_lane, control_lane=control_lane, minimum_height=minimum_height,
                    )
            imgui.end_table()
        imgui.pop_style_var()

    def _draw_collapsible_settings_section(
        self,
        section_key: str,
        title: str,
        description: str,
    ) -> bool:
        """Draw a dense custom disclosure card for low-frequency settings; in search results only its title waits."""
        if self._search_render is not None:
            self._draw_settings_heading(title, description)
            return True
        unit = self._unified_unit or (lambda value: float(value))
        compact = self._settings_compact_density()
        forced_open = bool(self._unified_search.strip())
        expanded = bool(self._unified_advanced_sections.get(section_key, False))
        description = self._settings_row_description("section:" + section_key, description)
        card_height = max((64.0 if compact else 78.0) if description else (48.0 if compact else 60.0),
                          unit((76 if compact else 94) if description else (60 if compact else 76)))

        if self._begin_settings_item(f"section:{section_key}", card_height):
            available = imgui.get_content_region_avail()
            clicked = CustomWidgets.invisible_button(
                f"##UnifiedSettingsSection_{section_key}",
                (max(1.0, available[0]), max(1.0, available[1])),
                sound_key="settings:section",
            )
            pmin = imgui.get_item_rect_min()
            pmax = imgui.get_item_rect_max()
            hovered = imgui.is_item_hovered()
            dl = imgui.get_window_draw_list()
            if hovered:
                draw_smooth_rect_filled(
                    dl,
                    pmin,
                    pmax,
                    imgui.get_color_u32(_SETTINGS_HOVER),
                    unit(10 if compact else 12),
                    target="controls",
                )

            arrow_size = max(16.0, unit(22))
            arrow_rect = (
                (pmax[0] - arrow_size, pmin[1]),
                (pmax[0], pmax[1]),
            )
            text_right = arrow_rect[0][0] - max(8.0, unit(12))
            mid_y = (pmin[1] + pmax[1]) * 0.5
            self.app.font_manager.push_h3_font(max(12.0, unit(24)))
            draw_ellipsized_text(
                dl,
                (pmin[0], pmin[1]),
                (text_right, mid_y if description else pmax[1]),
                _T(title),
                _SETTINGS_TEXT,
                (0.0, 0.5),
            )
            self.app.font_manager.pop_font()
            if description:
                self.app.font_manager.push_h4_font(max(10.0, unit(18)))
                draw_ellipsized_text(
                    dl, (pmin[0], mid_y), (text_right, pmax[1]),
                    _T(description), _SETTINGS_MUTED, (0.0, 0.5),
                )
                self.app.font_manager.pop_font()
            draw_dropdown_arrow(
                dl,
                arrow_rect[0],
                arrow_rect[1],
                _SETTINGS_MUTED if not hovered else _SETTINGS_TEXT,
                expanded=expanded or forced_open,
                size=arrow_size * 0.7,
            )
            if hovered:
                request_item_tooltip(
                    _T("Click to collapse")
                    if expanded
                    else _T("Click to expand")
                )
            if clicked:
                expanded = not expanded
                self._unified_advanced_sections[section_key] = expanded
        self._end_settings_item()
        return expanded or forced_open

    def _draw_action_row(
        self,
        row_id: str,
        label: str,
        description: str,
        action_label: str,
        action,
        *,
        control_width: float = 236.0,
    ) -> bool:
        def control(width: float, height: float) -> None:
            if CustomWidgets.button(_T(action_label), (width, height)):
                action()

        return self._draw_settings_row(
            row_id,
            label,
            description,
            control,
            control_width=control_width,
        )

    def _draw_readonly_row(
        self,
        row_id: str,
        label: str,
        description: str,
        value: str,
    ) -> bool:
        unit = self._unified_unit or (lambda item: float(item))

        def control(width: float, _height: float) -> None:
            self.app.font_manager.push_h3_font(max(12.0, unit(22)))
            imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + width)
            imgui.text_colored(_SETTINGS_MUTED, value)
            imgui.pop_text_wrap_pos()
            self.app.font_manager.pop_font()

        return self._draw_settings_row(
            row_id,
            label,
            description,
            control,
            control_width=280.0,
            description_essential=True,
        )

    def _draw_bool_row(self, prop_name: str, label: str, description: str) -> bool:
        pref = get_pref()

        def control(_width: float, _height: float) -> None:
            changed, value = CustomWidgets.bool_toggle(
                "##value",
                bool(getattr(pref, prop_name)),
                sound_key="switch",
            )
            if changed:
                setattr(pref, prop_name, value)

        return self._draw_settings_row(prop_name, label, description, control, control_width=54.0)

    def _draw_int_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        minimum: int,
        maximum: int,
        *,
        control_width: float = 236.0,
        display_format: str = "%d",
    ) -> bool:
        pref = get_pref()
        default_value = self._settings_property_default(pref, prop_name)

        def control(width: float, height: float) -> None:
            key = f"pref:{prop_name}"
            drag = self._unified_drags.get(key)
            if drag is None:
                drag = Drag(drag_style(), f"##UnifiedDrag_{prop_name}")
                self._unified_drags[key] = drag
            drag_width, gap, reset_size = self._settings_numeric_widths(
                width,
                height,
                default_value is not None,
            )
            changed, value = (
                drag.style(drag_style())
                .size(drag_width, height)
                .range(minimum, maximum)
                .speed(1.0)
                .fmt(display_format)
                .reset_to(default_value)
                .render(int(getattr(pref, prop_name)))
            )
            if changed:
                setattr(pref, prop_name, int(value))
            if default_value is not None:
                imgui.same_line(0.0, gap)
                if self._draw_settings_reset_button(key, reset_size):
                    setattr(pref, prop_name, int(default_value))

        return self._draw_settings_row(
            prop_name, label, description, control, control_width=control_width
        )

    def _draw_float_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        minimum: float,
        maximum: float,
        *,
        control_width: float = 236.0,
    ) -> bool:
        pref = get_pref()
        default_value = self._settings_property_default(pref, prop_name)

        def control(width: float, height: float) -> None:
            key = f"pref:{prop_name}"
            drag = self._unified_drags.get(key)
            if drag is None:
                drag = Drag(drag_style(), f"##UnifiedDrag_{prop_name}")
                self._unified_drags[key] = drag
            span = max(0.0, float(maximum) - float(minimum))
            precision = 4 if span <= 0.01 else (3 if span <= 0.1 else 2)
            speed = max(span / 100.0, 10 ** (-precision))
            drag_width, gap, reset_size = self._settings_numeric_widths(
                width,
                height,
                default_value is not None,
            )
            changed, value = (
                drag.style(drag_style())
                .size(drag_width, height)
                .range(minimum, maximum)
                .speed(speed)
                .fmt(f"%.{precision}f")
                .reset_to(default_value)
                .render(float(getattr(pref, prop_name)))
            )
            if changed:
                setattr(pref, prop_name, float(value))
            if default_value is not None:
                imgui.same_line(0.0, gap)
                if self._draw_settings_reset_button(key, reset_size):
                    setattr(pref, prop_name, float(default_value))

        return self._draw_settings_row(
            prop_name, label, description, control, control_width=control_width
        )

    def _draw_text_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        *,
        password: bool = False,
        control_width: float = 236.0,
    ) -> bool:
        pref = get_pref()

        def control(width: float, _height: float) -> None:
            scope = push_text_input()
            imgui.set_next_item_width(width)
            input_flags = imgui.InputTextFlags.PASSWORD if password else imgui.InputTextFlags.NONE
            changed, value = imgui.input_text(
                "##value",
                str(getattr(pref, prop_name)),
                input_flags,
            )
            scope.pop()
            if changed:
                setattr(pref, prop_name, value)

        return self._draw_full_width_settings_row(
            prop_name,
            label,
            description,
            control,
            control_height=max(32.0, (self._unified_unit or float)(44)),
        )

    def _choose_output_directory(self) -> None:
        """Open Blender's directory selector and persist its selected path."""

        if self._output_directory_picker:
            FileCallbackRegistry.unregister_callback(self._output_directory_picker)
            self._output_directory_picker = ""

        def selected(directory: str) -> None:
            self._output_directory_picker = ""
            get_pref().output_cache_dir = str(directory)

        callback_id = FileCallbackRegistry.register_callback(selected)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        self._output_directory_picker = callback_id
        initial_directory = str(get_pref().output_cache_dir or "")

        def invoke(_context: bpy.types.Context) -> None:
            if self._output_directory_picker != callback_id:
                return
            if self.app.is_closed() or self.app.should_exit():
                FileCallbackRegistry.unregister_callback(callback_id)
                self._output_directory_picker = ""
                return
            try:
                bpy.ops.bas.directory_selector(
                    "INVOKE_DEFAULT",
                    callback_id=callback_id,
                    directory=initial_directory,
                )
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                self._output_directory_picker = ""
                logger.exception("Cannot open output directory selector")
                self.app.push_error_message(_T("Could not open the directory picker"))

        self.app.schedule_action(invoke)

    def _draw_output_directory_row(self) -> bool:
        pref = get_pref()
        unit = self._unified_unit or (lambda value: float(value))
        field_height = max(32.0, unit(44))
        button_height = max(30.0, unit(40))
        gap = max(6.0, unit(8))

        def control(width: float, _height: float) -> None:
            scope = push_text_input()
            imgui.set_next_item_width(width)
            imgui.input_text("##value", str(pref.output_cache_dir), imgui.InputTextFlags.READ_ONLY)
            scope.pop()

            button_width = max(1.0, (width - gap) * 0.5)
            if CustomWidgets.button(
                _T("Open output folder"), (button_width, button_height)
            ):
                open_dir(pref.output_cache_dir)
            imgui.same_line(spacing=gap)
            if CustomWidgets.button(
                _T("Choose output folder"), (button_width, button_height)
            ):
                self._choose_output_directory()

        description = (
            "Output cache directory is not writable."
            if pref.output_cache_dir_not_writable
            else "Generated files and temporary references are stored here; persistent history uses a stable generation_history folder."
        )
        return self._draw_full_width_settings_row(
            "output_cache_dir",
            "Output cache directory",
            description,
            control,
            control_height=field_height + gap + button_height,
        )

    def _choose_asset_library_path(self) -> None:
        """Open Blender's directory selector and switch the asset library to the chosen folder."""

        if self._asset_library_picker:
            FileCallbackRegistry.unregister_callback(self._asset_library_picker)
            self._asset_library_picker = ""

        def selected(directory: str) -> None:
            self._asset_library_picker = ""
            if not directory.strip():
                return
            try:
                AssetLibraryService.change_root(Path(directory))
            except (OSError, ValueError, RuntimeError) as error:
                self.app.push_error_message(_T(str(error)))

        callback_id = FileCallbackRegistry.register_callback(selected)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        self._asset_library_picker = callback_id
        initial_directory = str(AssetLibraryService.get_instance().store.root)

        def invoke(_context: bpy.types.Context) -> None:
            if self._asset_library_picker != callback_id:
                return
            if self.app.is_closed() or self.app.should_exit():
                FileCallbackRegistry.unregister_callback(callback_id)
                self._asset_library_picker = ""
                return
            try:
                bpy.ops.bas.directory_selector(
                    "INVOKE_DEFAULT",
                    callback_id=callback_id,
                    directory=initial_directory,
                )
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                self._asset_library_picker = ""
                logger.exception("Cannot open asset library directory selector")
                self.app.push_error_message(_T("Could not open the directory picker"))

        self.app.schedule_action(invoke)

    def _draw_asset_library_path_row(self) -> bool:
        service = AssetLibraryService.get_instance()
        locked = AssetLibraryService.root_controlled_by_environment()
        unit = self._unified_unit or (lambda value: float(value))
        field_height = max(32.0, unit(44))
        button_height = max(30.0, unit(40))
        gap = max(6.0, unit(8))

        def control(width: float, _height: float) -> None:
            root = str(service.store.root)
            scope = push_text_input()
            imgui.set_next_item_width(width)
            imgui.input_text("##value", root, imgui.InputTextFlags.READ_ONLY)
            scope.pop()

            button_width = max(1.0, (width - gap) * 0.5)
            if CustomWidgets.button(
                _T("Open asset library folder"), (button_width, button_height)
            ):
                open_dir(root)
            imgui.same_line(spacing=gap)
            imgui.begin_disabled(locked or service.importing or AssetLibraryService.moving())
            if CustomWidgets.button(
                _T("Choose asset library folder"), (button_width, button_height)
            ):
                self._choose_asset_library_path()
            imgui.end_disabled()

        description = (
            "Asset library path is controlled by the environment"
            if locked
            else "Assets you save or import are stored here. Changing the folder moves the whole library into the chosen empty folder."
        )
        return self._draw_full_width_settings_row(
            "asset_library_path",
            "Asset library path",
            description,
            control,
            control_height=field_height + gap + button_height,
        )

    def _draw_multiline_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        *,
        height: float = 72.0,
    ) -> bool:
        pref = get_pref()

        unit = self._unified_unit or (lambda value: float(value))
        resolved_height = max(56.0, unit(height))

        def control(width: float, _height: float) -> None:
            scope = push_text_input()
            changed, value = imgui.input_text_multiline(
                "##value",
                str(getattr(pref, prop_name)),
                (width, resolved_height),
                imgui.InputTextFlags.WORD_WRAP,
            )
            scope.pop()
            if changed:
                setattr(pref, prop_name, value)

        return self._draw_full_width_settings_row(
            prop_name,
            label,
            description,
            control,
            control_height=resolved_height,
        )

    def _draw_enum_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        items: tuple[tuple[str, str, str], ...] | list[tuple[str, str, str]],
        *,
        control_width: float = 236.0,
    ) -> bool:
        pref = get_pref()
        choices = tuple(items)
        visual = _SETTINGS_VISUAL_CHOICES.get(prop_name)
        # Unify the lighter common-page treatment across every page: themes use
        # compact swatch chips and pure-text options use a right-aligned pill
        # segmented control. Graphical previews (corners, effects, density,
        # presence, cards, narration) keep their full-size cards.
        if visual == "swatches":
            return self._draw_theme_chips_row(prop_name, label, description, choices)
        if visual == "segments":
            return self._draw_compact_choice_row(
                prop_name, label, description, choices,
                control_width=control_width if control_width > 80.0 else 220.0,
            )
        if visual is not None:
            return self._draw_visual_enum_row(prop_name, label, description, choices, visual)

        def control(width: float, height: float) -> None:
            current = str(getattr(pref, prop_name))
            preview = next((item[1] for item in choices if item[0] == current), current)
            key = f"pref:{prop_name}"
            dropdown = self._unified_dropdowns.get(key)
            if dropdown is None:
                dropdown = Dropdown(dropdown_style(), f"##UnifiedDropdown_{prop_name}")
                self._unified_dropdowns[key] = dropdown
            changed, value = (
                dropdown.style(dropdown_style())
                .size(width, height)
                .render(
                    _T(preview),
                    [(identifier, _T(item_label)) for identifier, item_label, _desc in choices],
                    current,
                )
            )
            if changed:
                setattr(pref, prop_name, str(value))
                if prop_name == "assistant_presence":
                    # A companion level also sets the surfaces it names.
                    self.app.choose_presence(str(value))

        return self._draw_settings_row(
            prop_name, label, description, control, control_width=control_width
        )

    def _draw_visual_enum_row(
        self, prop_name: str, label: str, description: str,
        choices: tuple[tuple[str, str, str], ...], preview: str,
    ) -> bool:
        unit = self._unified_unit or (lambda value: float(value))
        font_size = max(11.0, unit(20))

        def measure(width: float) -> float:
            self.app.font_manager.push_h4_font(font_size)
            try:
                return settings_choice_height(choices, width, preview=preview, unit=unit(1))
            finally:
                self.app.font_manager.pop_font()

        def control(available: float, _height: float) -> None:
            self.app.font_manager.push_h4_font(font_size)
            pref = get_pref()
            changed, value = draw_settings_choices(
                "UnifiedChoice_" + prop_name, str(getattr(pref, prop_name)), choices,
                available, preview=preview, unit=unit(1),
            )
            self.app.font_manager.pop_font()
            if changed:
                setattr(pref, prop_name, str(value))
                if prop_name == "assistant_presence":
                    # A companion level also sets the surfaces it names.
                    self.app.choose_presence(str(value))

        return self._draw_full_width_settings_row(
            prop_name, label, description, control, control_height=measure,
        )

    def _draw_compact_choice_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        items: tuple[tuple[str, str, str], ...] | list[tuple[str, str, str]],
        *,
        control_width: float = 220.0,
        current: str | None = None,
        on_change: Callable[[str], object] | None = None,
        description_essential: bool = False,
    ) -> bool:
        """A right-aligned pill segmented selector for the common page's lighter rhythm.

        It edits the preference ``prop_name`` unless ``current`` and ``on_change``
        supply a value kept elsewhere, such as the Agent configuration.
        """
        pref = get_pref()
        choices = tuple(items)

        def control(width: float, height: float) -> None:
            key = f"pref:{prop_name}"
            segment = self._unified_segments.get(key)
            if segment is None:
                segment = SegmentedControl(segmented_control_style(), f"##UnifiedSegment_{prop_name}")
                self._unified_segments[key] = segment
            selected = str(getattr(pref, prop_name)) if current is None else current
            theme = get_theme()
            changed, value = (
                segment.style(segmented_control_style(
                    rounding=min(height * 0.5, theme.radius.control),
                    text_padding=8.0,
                    min_item_width=44.0,
                ))
                .size(width, height)
                .render(
                    [(identifier, _T(item_label)) for identifier, item_label, _desc in choices],
                    selected,
                )
            )
            if changed and on_change is not None:
                on_change(str(value))
            elif changed:
                setattr(pref, prop_name, str(value))
                if prop_name == "assistant_presence":
                    # A companion level also sets the surfaces it names.
                    self.app.choose_presence(str(value))

        return self._draw_settings_row(
            prop_name, label, description, control, control_width=control_width,
            description_essential=description_essential,
            control_labels=tuple(item_label for _identifier, item_label, _desc in choices),
        )

    def _draw_agent_custom_instructions_row(self, row_id: str, label: str, description: str, current: str) -> bool:
        """The custom instructions box; only Save writes the text.

        Typed text stays a draft, marked unsaved, until Save or Discard; it is
        kept when the window closes and shared by every page that shows the box.
        """
        unit = self._unified_unit or (lambda value: float(value))
        box = max(72.0, unit(132))
        bar = max(28.0, unit(44))
        gap = max(4.0, unit(10))
        draft = _CUSTOM_INSTRUCTIONS_DRAFT

        def control(width: float, _height: float) -> None:
            text = current if draft.text is None else draft.text
            scope = push_text_input()
            changed, value = imgui.input_text_multiline("##value", text, (width, box), imgui.InputTextFlags.WORD_WRAP)
            scope.pop()
            if changed:
                draft.text = value[:CUSTOM_INSTRUCTIONS_LIMIT]
                text = draft.text
            if draft.text is not None and draft.text == current:
                draft.text = None
            dirty = draft.text is not None
            left, top = imgui.get_item_rect_min()[0], imgui.get_item_rect_max()[1] + gap
            theme = get_theme()
            save_label, discard_label = _T("Save"), _T("Discard changes")
            pad = max(16.0, unit(36))
            save_width = imgui.calc_text_size(save_label)[0] + pad
            discard_width = imgui.calc_text_size(discard_label)[0] + pad
            right = left + width
            buttons = theme.controls.buttons
            rounding = theme.radius.control_inner
            imgui.begin_disabled(not dirty)
            try:
                saved = (Button(text_button_style(buttons.primary.fill, buttons.primary.label, rounding=rounding),
                                "##SaveInstructions")
                         .position(right - save_width, top).size(save_width, bar).render(save_label))
            finally:
                imgui.end_disabled()
            if dirty and saved:
                if self._set_agent_reply_settings(custom_instructions=draft.text):
                    draft.text = None
            count = f"{len(text)} / {CUSTOM_INSTRUCTIONS_LIMIT}"
            count_right = right - save_width - gap
            if dirty:
                discard_x = count_right - discard_width
                if (Button(text_button_style(buttons.default.fill, buttons.default.label, rounding=rounding),
                           "##DiscardInstructions")
                        .position(discard_x, top).size(discard_width, bar).render(discard_label)):
                    draft.text = None
                count_right = discard_x - gap
                imgui.set_cursor_screen_pos((left, top + (bar - imgui.get_text_line_height()) * .5))
                imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
                imgui.text("● " + _T("Unsaved"))
                imgui.pop_style_color()
            count_width = imgui.calc_text_size(count)[0]
            imgui.set_cursor_screen_pos((count_right - count_width, top + (bar - imgui.get_text_line_height()) * .5))
            imgui.text_disabled(count)
            imgui.set_cursor_screen_pos((left, top))
            imgui.dummy((width, bar))

        return self._draw_full_width_settings_row(
            row_id, label, description, control, control_height=box + gap + bar, description_essential=True,
        )

    def _draw_mode_row(self, row_id: str, label: str, description: str) -> bool:
        """The Studio mode (customization.presence): one choice for sound, commentary, heroes and cards.

        ``description`` is what search finds; the row shows the mode's summary,
        or Custom and what differs once a value was changed on its own. Each
        segment's hover card lists what that mode sets.
        """
        pref = get_pref()
        config = self.app.agent_panel.service.config
        level = str(pref.assistant_presence)
        differences = presence_differences(pref, hero_bar=bool(config.role_bar_floating()["visible"]),
                                           cards=bool(config.action_card_settings()["enabled"]))
        names = {identifier: name for identifier, name, _detail in _PRESENCE_CHOICES}
        if differences:
            shown = _T("Custom · differs from {mode}: {items}").format(
                mode=_T(names.get(level, level)),
                items=_T(", ").join(_T(_MODE_DIFFERENCES[key]) for key in differences))
        else:
            shown = _T(_MODE_SUMMARIES.get(level, description))

        def explain(_index: int, value: object, text: str) -> None:
            request_item_tooltip("\n".join((text, *(_T(line) for line in _MODE_DETAILS.get(str(value), ())))))

        def control(width: float, height: float) -> None:
            key = "mode:" + row_id
            segment = self._unified_segments.get(key)
            if segment is None:
                segment = SegmentedControl(segmented_control_style(), "##UnifiedMode_" + row_id)
                self._unified_segments[key] = segment
            theme = get_theme()
            changed, value = (
                segment.style(segmented_control_style(rounding=min(height * 0.5, theme.radius.control),
                                                      text_padding=8.0, min_item_width=44.0))
                .size(width, height)
                .on_item_hovered(explain)
                .render([(identifier, _T(name)) for identifier, name, _detail in _PRESENCE_CHOICES],
                        None if differences else level)
            )
            if changed:
                # Choosing a mode, even the stored one while Custom, writes everything it names.
                self.app.choose_presence(str(value))

        return self._draw_settings_row(
            row_id, label, shown, control, control_width=340.0, description_essential=True,
            control_labels=tuple(name for _identifier, name, _detail in _PRESENCE_CHOICES))

    def _draw_theme_chips_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        choices: tuple[tuple[str, str, str], ...],
        *,
        control_width: float | None = None,
    ) -> bool:
        """Compact swatch chips for the common page instead of the full swatch cards."""
        if control_width is None:
            # Room for a four-character CJK theme name in every chip.
            control_width = max(320.0, 88.0 * len(choices))
        pref = get_pref()
        unit = self._unified_unit or (lambda value: float(value))
        font_size = max(10.0, unit(18))
        chip_height = max(40.0, unit(46))

        def control(width: float, height: float) -> None:
            self.app.font_manager.push_h4_font(font_size)
            try:
                current = str(getattr(pref, prop_name))
                changed, value = draw_compact_swatch_chips(
                    "UnifiedThemeChips_" + prop_name, current, choices, width, height, unit=unit(1),
                )
            finally:
                self.app.font_manager.pop_font()
            if changed:
                setattr(pref, prop_name, value)

        return self._draw_settings_row(
            prop_name, label, description, control,
            control_width=control_width, control_height=chip_height,
        )

    def _set_reasoning_display_style(self, style: str) -> None:
        """Apply one queued choice and keep the prior style if saving fails."""
        if not isinstance(style, str) or style not in {"ENERGY", "LED"}:
            raise ValueError("Unknown reasoning control style")
        pref = get_pref()
        previous = pref.genesis_reasoning_display_style
        if previous == style:
            return
        pref.genesis_reasoning_display_style = style
        try:
            result = bpy.ops.wm.save_userpref()
            if "FINISHED" not in result:
                raise RuntimeError("Could not save the reasoning control style")
        except Exception:
            pref.genesis_reasoning_display_style = previous
            logger.exception("Cannot save reasoning control style")
            self.app.push_error_message(_T("Could not save the reasoning control style. Please try again."))

    def _draw_reasoning_style_row(self, row_id: str, label: str, description: str) -> bool:
        """Show the single style editor with the real, detached gauge preview."""
        font_size = imgui.get_font_size()
        dropdown_height = max(30.0, font_size * 2.5)
        gap = font_size * .75
        current = get_pref().genesis_reasoning_display_style
        # Match the borderless settings child's content width before opening
        # it: LED labels can wrap into multiple rows at narrow widths/locales.
        padding_x, _padding_y = self._settings_item_padding()
        content_width = max(1.0, imgui.get_content_region_avail()[0] - padding_x * 2.0)
        preview_width = min(content_width, font_size * 32.0)
        preview_height = measure_reasoning_style_preview(current, preview_width)

        def control(width: float, _height: float) -> None:
            choices = (("ENERGY", _T("Electronic energy bar")), ("LED", _T("LED level modules")))
            preview = next((title for value, title in choices if value == current), choices[0][1])
            key = "pref:genesis_reasoning_display_style"
            dropdown = self._unified_dropdowns.get(key)
            if dropdown is None:
                dropdown = Dropdown(dropdown_style(), "##UnifiedDropdown_genesis_reasoning_display_style")
                self._unified_dropdowns[key] = dropdown
            start_y = imgui.get_cursor_pos_y()
            changed, value = dropdown.style(dropdown_style()).size(
                min(width, font_size * 20.0), dropdown_height,
            ).render(preview, choices, current)
            if changed:
                def save(_context: bpy.types.Context) -> None:
                    self._set_reasoning_display_style(str(value))
                self.app.schedule_action(save)
            imgui.set_cursor_pos_y(start_y + dropdown_height + gap)
            draw_reasoning_style_preview(current, preview_width)

        return self._draw_full_width_settings_row(
            row_id, label, description, control,
            control_height=dropdown_height + gap + preview_height,
        )

    def _draw_agent_web_bool_row(
        self,
        field: str,
        label: str,
        description: str,
        current: bool,
    ) -> bool:
        def control(_width: float, _height: float) -> None:
            changed, value = CustomWidgets.bool_toggle(
                "##value",
                current,
                sound_key="switch",
            )
            if changed:
                self._set_agent_web_settings(**{field: bool(value)})

        return self._draw_settings_row(
            f"agent_web:{field}",
            label,
            description,
            control,
            control_width=54.0,
        )

    def _draw_agent_web_int_row(
        self,
        field: str,
        label: str,
        description: str,
        current: int,
        *,
        control_width: float = 236.0,
    ) -> bool:
        minimum, maximum = WEB_INTEGER_LIMITS[field]

        def control(width: float, height: float) -> None:
            key = f"agent_web:{field}"
            drag = self._unified_drags.get(key)
            if drag is None:
                drag = Drag(drag_style(), f"##UnifiedDrag_agent_web_{field}")
                self._unified_drags[key] = drag
            changed, value = (
                drag.style(drag_style())
                .size(width, height)
                .range(minimum, maximum)
                .speed(max(1.0, (maximum - minimum) / 200.0))
                .fmt("%d")
                .render(current)
            )
            if changed:
                self._set_agent_web_settings(**{field: int(value)})

        return self._draw_settings_row(
            f"agent_web:{field}",
            label,
            description,
            control,
            control_width=control_width,
        )

    def _draw_color_row(
        self,
        prop_name: str,
        label: str,
        description: str,
        *,
        control_width: float = 236.0,
    ) -> bool:
        pref = get_pref()
        default_value = self._settings_property_default(pref, prop_name)
        swatch_height = max(imgui.get_text_line_height() * 1.6, 26.0)

        def control(_width: float, _height: float) -> None:
            color = getattr(pref, prop_name)
            changed, value = CustomWidgets.color_edit_swatch(
                f"UnifiedSettingsColor_{prop_name}",
                color,
                width=_width,
                show_alpha=len(color) >= 4,
                popup_id=f"UnifiedSettingsColorPicker_{prop_name}",
                context=getattr(self.app, "context", None),
            )
            reset = try_backspace_reset(default_value)
            if reset is not None:
                changed, value = True, reset
            if changed:
                color[:] = value

        return self._draw_settings_row(
            prop_name,
            label,
            description,
            control,
            control_width=control_width,
            control_height=swatch_height,
        )

    def _restore_recommended_display_layout(self) -> None:
        from ...preferences import restore_recommended_display_layout

        restore_recommended_display_layout(
            get_pref(), getattr(self.app, "context", None), app=self.app
        )
        self.app.push_info_message(_T("Recommended display layout restored"))

    def _restore_clear_confirmations(self) -> None:
        get_pref().skipped_clear_confirmations = ""
        self.app.push_info_message(_T("Clear confirmations restored"))

    def _draw_action_card_switch(self, key: str, label: str, description: str) -> bool:
        config = self.app.agent_panel.service.config
        settings = config.action_card_settings()

        def control(_width: float, _height: float) -> None:
            changed, value = CustomWidgets.bool_toggle("##value", settings[key], sound_key="switch")
            if changed:
                def save(_context=None):
                    try:
                        config.set_action_card_settings(**{key: value})
                    except (OSError, ValueError, TypeError) as exc:
                        self.app.push_error_message(str(exc))
                self.app.schedule_action(save)

        return self._draw_settings_row("action_cards_" + key, label, description, control, control_width=54.0)

    def _draw_hero_bar_row(self, row_id: str, label: str, description: str) -> bool:
        config = self.app.agent_panel.service.config
        visible = config.role_bar_floating()["visible"]

        def control(_width: float, _height: float) -> None:
            changed, value = CustomWidgets.bool_toggle("##value", visible, sound_key="switch")
            if changed:
                def save(_context: bpy.types.Context) -> None:
                    try:
                        config.set_role_bar_floating(visible=value)
                    except (OSError, ValueError) as exc:
                        self.app.push_error_message(str(exc))
                self.app.schedule_action(save)

        return self._draw_settings_row(row_id, label, description, control, control_width=54.0)

    def _draw_card_hero_switches(self) -> None:
        """One switch per viewport surface; Display in the sidebar edits the same values."""
        self._draw_settings_heading("Cards and heroes", "Choose which card and hero surfaces stay in the viewport.")
        self._draw_action_card_switch(
            "enabled", "Show action cards",
            "Show the card tray and hand in the viewport. Running card tasks stay in the activity island.")
        self._draw_hero_bar_row(
            "hero_command_bar", "Show hero command bar",
            "Show the hero bar in the viewport. Heroes keep working in conversations. "
            "Assistant presence On request also hides it.")

    def _welcome_media_service(self):
        """Resolve the optional welcome-media adapter without importing it eagerly.

        WelcomeHub owns the presentation lifecycle, while the media adapter is
        allowed to arrive independently. Keeping this lookup soft lets the
        settings page ship before the decoder/thumbnail service is registered.
        """
        service = getattr(self.app, "welcome_media", None)
        if service is not None:
            return service
        hub = getattr(self.app, "welcome_hub", None)
        return getattr(hub, "welcome_media", None)

    def _apply_welcome_media_selection(self, media_kind: str, raw_path: str) -> None:
        """Persist a selected source and hand it to the optional media adapter."""
        path = str(Path(raw_path).expanduser())
        pref = get_pref()
        if media_kind == "image":
            pref.welcome_page_image_path = path
            pref.welcome_page_video_path = ""
            pref.welcome_page_thumbnail_path = ""
            pref.welcome_page_media_source = "IMAGE"
        else:
            pref.welcome_page_video_path = path
            pref.welcome_page_image_path = ""
            pref.welcome_page_media_source = "VIDEO"
            # A newly selected video must not keep a stale thumbnail from a
            # previous source while the adapter is preparing the replacement.
            pref.welcome_page_thumbnail_path = ""

        service = self._welcome_media_service()
        setter = getattr(service, "set_custom_media", None) if service is not None else None
        pending = False
        if callable(setter):
            try:
                result = setter(media_kind, path)
                if isinstance(result, dict):
                    pending = bool(result.get("pending"))
                    if result.get("image_path"):
                        pref.welcome_page_image_path = str(result["image_path"])
                    if result.get("video_path"):
                        pref.welcome_page_video_path = str(result["video_path"])
                    if result.get("thumbnail_path"):
                        pref.welcome_page_thumbnail_path = str(result["thumbnail_path"])
            except Exception as error:  # noqa: BLE001 - keep settings usable offline
                logger.exception("Cannot hand welcome media to the adapter")
                self.app.push_error_message(_T("Could not prepare the welcome page media") + ": " + str(error))

        if media_kind == "video" and not pending:
            self._capture_welcome_thumbnail()

    def _capture_welcome_thumbnail(self) -> bool:
        """Ask the media adapter to generate a static frame for a custom video."""
        pref = get_pref()
        video_path = str(getattr(pref, "welcome_page_video_path", "") or "")
        if not video_path:
            self.app.push_error_message(_T("Choose a welcome page video first"))
            return False
        service = self._welcome_media_service()
        capture = getattr(service, "capture_thumbnail_from_video", None) if service is not None else None
        if not callable(capture):
            # This is an explicit adapter boundary, rather than a fake success:
            # the real decoder can fill the persisted path when it is available.
            self.app.push_info_message(_T("The welcome media service will generate the static thumbnail when available"))
            return False
        try:
            result = capture(video_path, timestamp=float(pref.welcome_page_thumbnail_time))
            if isinstance(result, dict):
                if result.get("pending"):
                    self.app.push_info_message(_T("Welcome page thumbnail is being prepared"))
                    return True
                result = result.get("thumbnail_path", "")
            if result:
                pref.welcome_page_thumbnail_path = str(result)
                self.app.push_info_message(_T("Welcome page thumbnail updated"))
                return True
            self.app.push_error_message(_T("Could not generate the welcome page thumbnail"))
        except Exception as error:  # noqa: BLE001 - media failures must not break settings
            logger.exception("Cannot capture welcome page thumbnail")
            self.app.push_error_message(_T("Could not generate the welcome page thumbnail") + ": " + str(error))
        return False

    def _choose_welcome_media(self, media_kind: str) -> None:
        """Open the shared Blender file picker for a welcome image or video."""
        if self._welcome_media_picker:
            FileCallbackRegistry.unregister_callback(self._welcome_media_picker)
            self._welcome_media_picker = ""
        if media_kind == "image":
            filter_glob = "*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff;*.gif;*.tga;*.exr;*.hdr"
            prop_name = "welcome_page_image_path"
        else:
            filter_glob = "*.mp4;*.webm;*.mov;*.mkv;*.avi;*.m4v;*.wmv;*.flv;*.ogv"
            prop_name = "welcome_page_video_path"

        def selected(paths) -> None:
            self._welcome_media_picker = ""
            if isinstance(paths, (str, Path)):
                paths = [paths]
            selected_path = next((str(item) for item in (paths or []) if str(item)), "")
            if selected_path:
                self._apply_welcome_media_selection(media_kind, selected_path)
            else:
                self.app.push_error_message(_T("No file or directory was selected"))

        callback_id = FileCallbackRegistry.register_callback(selected)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        self._welcome_media_picker = callback_id
        initial_path = str(getattr(get_pref(), prop_name, "") or "")

        def invoke(_context: bpy.types.Context) -> None:
            if self._welcome_media_picker != callback_id:
                return
            if self.app.is_closed() or self.app.should_exit():
                FileCallbackRegistry.unregister_callback(callback_id)
                self._welcome_media_picker = ""
                return
            try:
                result = bpy.ops.bas.file_importer(
                    "INVOKE_DEFAULT",
                    callback_id=callback_id,
                    filter_glob=filter_glob,
                    filepath=initial_path,
                )
                if not ({"RUNNING_MODAL", "FINISHED"} & set(result)):
                    raise RuntimeError(_T("Unable to open the file browser"))
            except Exception as error:  # noqa: BLE001 - Blender may not expose the operator in lightweight hosts
                FileCallbackRegistry.unregister_callback(callback_id)
                self._welcome_media_picker = ""
                logger.exception("Cannot open welcome media picker")
                self.app.push_error_message(_T("Unable to open the file browser") + ": " + str(error))

        self.app.schedule_action(invoke)

    def _restore_welcome_page_defaults(self) -> None:
        pref = get_pref()
        pref.welcome_page_media_source = "BUILT_IN"
        pref.welcome_page_image_path = ""
        pref.welcome_page_video_path = ""
        pref.welcome_page_thumbnail_path = ""
        pref.welcome_page_thumbnail_time = 1.0
        service = self._welcome_media_service()
        reset = getattr(service, "reset_custom_media", None) if service is not None else None
        if callable(reset):
            try:
                reset()
            except Exception:  # noqa: BLE001 - reset must not strand settings
                logger.exception("Cannot reset welcome media adapter")
        self.app.push_info_message(_T("Welcome page restored to the built-in artwork"))

    def _draw_welcome_page_settings(self) -> None:
        """Render custom welcome media controls under Appearance & Layout."""
        self._draw_settings_heading(
            "Welcome page",
            "Choose built-in artwork or a local image/video. Video sources can provide a static thumbnail for fallback.",
        )
        self._draw_enum_row(
            "welcome_page_media_source",
            "Welcome page media",
            "Select the artwork source used by the welcome page.",
            (
                ("BUILT_IN", "Built-in", "Use the InfHeartOS welcome artwork"),
                ("IMAGE", "Custom image", "Use a local image as the welcome artwork"),
                ("VIDEO", "Custom video", "Use a local video and its generated static thumbnail"),
            ),
        )
        source = str(getattr(get_pref(), "welcome_page_media_source", "BUILT_IN"))
        if source == "IMAGE":
            self._draw_action_row(
                "welcome_page_choose_image",
                "Choose welcome image",
                "Select a local image to use as the welcome page artwork.",
                "Choose image",
                lambda: self._choose_welcome_media("image"),
            )
            path = str(getattr(get_pref(), "welcome_page_image_path", "") or "")
            self._draw_readonly_row(
                "welcome_page_image_status",
                "Current image",
                "The selected source remains local to this Blender profile.",
                path or _T("No image selected"),
            )
        elif source == "VIDEO":
            self._draw_action_row(
                "welcome_page_choose_video",
                "Choose welcome video",
                "Select a local video; playback follows the Effects & Resources profile.",
                "Choose video",
                lambda: self._choose_welcome_media("video"),
            )
            pref = get_pref()
            video_path = str(getattr(pref, "welcome_page_video_path", "") or "")
            self._draw_readonly_row(
                "welcome_page_video_status",
                "Current video",
                "The video stays muted and uses the existing performance profile.",
                video_path or _T("No video selected"),
            )
            self._draw_float_row(
                "welcome_page_thumbnail_time",
                "Thumbnail time (seconds)",
                "Choose the frame used for the static fallback thumbnail.",
                0.0,
                3600.0,
                control_width=190.0,
            )
            self._draw_action_row(
                "welcome_page_capture_thumbnail",
                "Static thumbnail",
                "Capture a frame from the selected video for low effects or reduced motion.",
                "Capture thumbnail",
                self._capture_welcome_thumbnail,
            )
            thumbnail_path = str(getattr(pref, "welcome_page_thumbnail_path", "") or "")
            self._draw_readonly_row(
                "welcome_page_thumbnail_status",
                "Current thumbnail",
                "The generated frame is used whenever video playback is unavailable.",
                thumbnail_path or _T("No thumbnail generated"),
            )
        self._draw_action_row(
            "welcome_page_restore_default",
            "Restore default welcome page",
            "Clear custom media and return to the built-in InfHeartOS artwork.",
            "Restore default",
            self._restore_welcome_page_defaults,
        )

    def _draw_settings_welcome(self) -> None:
        """Dedicated navigation destination for welcome-page media."""
        self._draw_welcome_page_settings()

    def _draw_settings_appearance(self) -> None:
        self._draw_settings_heading("Appearance & Layout", "Theme, readable sizing and the shape of your workspace.")
        self._draw_enum_row("ui_theme", "Studio theme", "Palette used by the Studio panels and floating bars.", tuple(theme_manager.theme_items))
        self._draw_enum_row(
            "interface_language", "Interface Language", "Language of the add-on and Blender's interface",
            ((AUTOMATIC_LANGUAGE, "Automatic", "Follow the operating system language"),
             *((code, LANGUAGE_NAMES[code], "") for code in SUPPORTED_LOCALES)),
            control_width=190.0,
        )
        self._draw_settings_heading("Agent Mode", "Personalize the reasoning control in your conversations.")
        self._draw_reasoning_style_row(
            "genesis_reasoning_display_style",
            "Reasoning control style",
            "Choose an electronic energy bar or LED level modules, with a live preview below. The model’s reasoning settings remain unchanged.",
        )
        self._draw_settings_heading("Display and layout", "Adjust interface size, spacing and corners.")
        self._draw_settings_columns(
            "appearance_scale_density",
            lambda: self._draw_enum_row(
                "ui_scale_mode",
                "Interface size",
                "Choose automatic display adaptation or a custom interface size",
                (
                    ("AUTO", "Automatic fit", "Follow the current Blender window's display scale"),
                    ("CUSTOM", "Custom", "Use your preferred interface size"),
                ),
                control_width=190.0,
            ),
            lambda: self._draw_enum_row(
                "settings_density",
                "Settings density",
                "Choose how much information is visible in the settings center",
                (
                    ("STANDARD", "Balanced", "Balanced spacing and information density"),
                    (
                        "COMPACT",
                        "Compact",
                        "Show more settings without reducing primary text size",
                    ),
                    (
                        "COMFORTABLE",
                        "Comfortable",
                        "Use larger cards and wider spacing",
                    ),
                ),
                control_width=190.0,
            ),
        )
        if effective_scale_mode(get_pref()) == "CUSTOM":
            self._draw_int_row(
                "ui_scale_percent",
                "Custom UI size (%)",
                "Adjust text, icons and controls together",
                60,
                400,
                control_width=190.0,
            )
        else:
            self._draw_readonly_row(
                "ui_scale_auto_status",
                "Automatic fit",
                "Follow the current Blender window's display scale",
                _T("Adapts when the window or display changes"),
            )
        self._draw_int_row(
            "asset_bench_card_size_percent",
            "Asset bench card size (%)",
            "Smaller cards show more assets. Applies to both bench tabs; 100% keeps the default layout.",
            50,
            180,
            display_format="%d%%",
        )
        self._draw_settings_heading("Care mode", "Text size and readability")
        self._draw_int_row("ui_text_scale_percent", "Interface text size (%)",
                           "Adjust Studio interface text independently of interface size", 100, 200)
        self._draw_int_row("agent_chat_font_percent", "Agent chat text size (%)",
                           "Adjust Agent conversation text independently of interface text", 100, 200)
        self._draw_action_row(
            "restore_display_layout",
            "Recommended layout",
            "Restore automatic display sizing and recommended panel positions",
            "Restore",
            self._restore_recommended_display_layout,
        )
        self._draw_enum_row("ui_corner_style", "Corner style", "Choose theme defaults, true square corners or rounded controls.",
            (("THEME", "Theme default", "Keep this theme's original shape"),
             ("SQUARE", "Square", "Zero-radius controls and panels"),
             ("ROUND", "Rounded", "Classic circular corners"),
             ("SOFT", "Smooth rounded", "Continuous corner curves")))
        square = get_pref().ui_corner_style == "SQUARE"
        imgui.begin_disabled(square)
        self._draw_int_row(
            "corner_smoothing",
            "Corner smoothing",
            "0-100. 0 keeps circular corners; 45-75 is recommended; higher values increase the continuous-corner radius.",
            0,
            100,
            control_width=190.0,
        )
        self._draw_float_row(
            "corner_radius_scale",
            "Global corner radius",
            "Scale Studio control, card, panel, and window radii. Corner smoothing controls curve shape separately.",
            0.5,
            2.0,
            control_width=190.0,
        )
        self._draw_enum_row(
            "corner_smoothing_scope",
            "Corner smoothing scope",
            "Choose whether continuous corners affect shared controls only or connected Studio-drawn surfaces too.",
            (
                (
                    "CONTROLS",
                    "Common controls",
                    "Buttons, inputs, sliders, dropdowns, and shared cards.",
                ),
                (
                    "SURFACES",
                    "Studio surfaces",
                    "Common controls plus connected Studio panels and slot surfaces.",
                ),
            ),
            control_width=190.0,
        )
        imgui.end_disabled()
        self._draw_action_row(
            "open_welcome_page_settings",
            "Welcome page",
            "Choose built-in artwork or a local image/video and manage its static thumbnail.",
            "Customize welcome page",
            lambda: self.open_unified("welcome"),
        )
        self._draw_settings_heading("Viewport surfaces", "Choose which auxiliary surfaces remain visible in the 3D View.")
        self._draw_bool_row(
            "studio_yield_to_sidebar",
            "Auto-hide right panels when N sidebar opens",
            "Temporarily hide the asset bench, navigation rail and account bar while the native sidebar is open",
        )
        self._draw_int_row("image_plane_hud_font_size", "Image plane HUD font size", "Base font size for image plane labels.", 8, 36)
        self._draw_settings_columns(
            "appearance_viewport_surfaces",
            lambda: self._draw_bool_row(
                "show_world_env_panel",
                "World environment panel",
                "Show the world environment panel.",
            ),
            lambda: self._draw_bool_row(
                "is_draw_image",
                "Asset names and information",
                "Show names and media information above images and videos in the 3D viewport",
            ),
            lambda: self._draw_bool_row(
                "show_board_navigation",
                "Board navigation",
                "Show the board minimap navigation control.",
            ),
        )

    def _draw_settings_interaction(self) -> None:
        self._draw_settings_heading("Interaction & Alerts", "Choose how helpers, suggestions and task updates appear.")
        self._draw_inbox_settings()
        self._draw_enum_row("suggestion_policy", "Follow-up suggestions", "Choose when suggested actions appear.",
            (("AUTO", "Automatic", "Show relevant suggestions"), ("ALWAYS", "Always", "Always show suggestions"),
             ("MANUAL", "On request", "Show suggestions only when requested")))
        self._draw_mode_row("assistant_presence", "Mode",
                            "One choice for sound, commentary, heroes and cards.")
        self._draw_enum_row("card_presentation", "Action presentation", "Use cards or a compact list with the same actions.",
            (("CARDS", "Cards", "Illustrated action cards"), ("LIST", "Action list", "Compact text actions")))
        self._draw_bool_row("auto_open_subagent_windows", "Open subtask windows automatically", "Open task details automatically when a subtask starts.")
        self._draw_bool_row("agent_scene_marks", "Show where the Agent works",
                            "Briefly frame what the Agent looks at and mark the objects it reads or edits. Computer control always stays visible.")
        self._draw_action_row(
            "restore_clear_confirmations",
            "Restore clear confirmations",
            "Ask again before clear actions you set to Don't ask again",
            "Restore",
            self._restore_clear_confirmations,
        )
        self._draw_settings_heading("Drag and drop", "Choose what stays visible after an asset drop.")
        self._draw_bool_row(
            "history_reopen_after_scene_drop",
            "Return to history after scene drop",
            "Applies to drag-and-drop interactions in Generation History. When off, the floating window stays collapsed after assets are dropped into the scene; canceling the drag still restores it.",
        )
        self._draw_card_hero_switches()
        self._draw_settings_heading("Squad dialogue and narration", "One shared rhythm for heroes, task progress and training feedback.")
        self._draw_settings_columns(
            "appearance_agent_narration",
            lambda: self._draw_enum_row(
                "activity_narration_mode",
                "Narration mode",
                "Present commentary as short subtitles or a character speech bubble, then collapse it automatically when finished.",
                (
                    ("OFF", "Off", "Do not show Agent narration"),
                    ("STATUS", "Status bar", "Show only the current stage"),
                    ("DIALOG", "Dialogue", "Show a short commentary card"),
                    ("IMMERSIVE", "Immersive", "Emphasize stage changes"),
                ),
                control_width=190.0,
            ),
            lambda: self._draw_enum_row(
                "activity_narration_frequency",
                "Narration frequency",
                "Limit how often progress is narrated.",
                (
                    ("OFF", "Off", "Never narrate progress"),
                    ("KEY", "Quiet", "Start, waiting, completion and failure"),
                    ("STANDARD", "Standard", "Each major stage once"),
                    ("DETAILED", "Lively", "Include important sub-step changes"),
                ),
                control_width=190.0,
            ),
        )
        self._draw_settings_columns(
            "appearance_agent_celebration",
            lambda: self._draw_enum_row(
                "activity_narration_tone", "Commentary tone",
                "Choose the narrator's style independently of frequency",
                (("PROFESSIONAL", "Professional", "Concise, factual live commentary"),
                 ("LIVELY", "Lively", "Friendly commentary with a sense of occasion"),
                 ("ENERGETIC", "Energetic", "Emphasize real turning points and completed work")),
                control_width=190.0,
            ),
            lambda: self._draw_enum_row(
                "activity_celebration",
                "Completion celebration",
                "Visual feedback after a real successful result.",
                (
                    ("OFF", "Off", "No completion effect"),
                    ("LIGHT", "Light", "Short neon highlight"),
                    ("STANDARD", "Standard", "Highlight and brief spark"),
                    ("MILESTONE", "Milestone", "Strongest non-blocking treatment"),
                ),
                control_width=190.0,
            ),
        )
        self._draw_companion_settings()
        self._draw_enum_row("activity_island_size", "Activity island size", "Choose the text and control size of the activity island",
            (("STANDARD", "Standard", "Readable text with a compact footprint"),
             ("COMFORTABLE", "Comfortable", "Larger text and more generous controls"),
             ("LARGE", "Large text", "Extra-large text and controls")))
        self._draw_action_row("temporary_focus", "Temporary focus", "Suppress automatic sounds and decorative interruptions until you turn focus off.",
            "Leave focus" if focus_enabled() else "Enter focus", self._toggle_temporary_focus)

    def _draw_companion_settings(self) -> None:
        """Aurora, the wallet companion: whether she stands in the viewport, her looks and her place."""
        self._draw_settings_heading("Aurora companion",
                                    "She watches your credits and Genesis CP in the viewport.")
        self._draw_bool_row("studio_companion_shown", "Show Aurora in the viewport",
                            "Off, she waits on the corner of your avatar in the account bar.")
        for key, label, description in (
                ("scale", "Size", "Her height compared with her full size."),
                ("opacity", "Opacity", "While idle; hovering her or her speaking shows 100%."),
                ("brightness", "Brightness", "While idle; hovering her or her speaking shows 100%."),
                ("fade", "Bottom fade", "Eases the bottom of her bust out above the plate; 0% keeps her whole.")):
            prop_name, minimum, maximum = COMPANION_LOOKS[key]
            self._draw_int_row(prop_name, label, description, minimum, maximum, control_width=190.0,
                               display_format="%d%%")
        self._draw_action_row("studio_companion_place", "Place in the viewport",
                              "Where she stands in this layout; drag her to move.", "Back to the default place",
                              self.app.wallet_companion.reset_place)

    def _draw_settings_effects(self) -> None:
        self._draw_settings_heading("Effects & Resources", "Higher settings allow richer interface effects; generation quality stays the same.")
        self._draw_enum_row("ui_effects_profile", "Interface effects", "Welcome video: static on Low, hover on Balanced, autoplay on Rich or higher. Always muted.",
            (("LOW", "Low · Lightweight", "Static decoration and manual media previews"),
             ("BALANCED", "Medium · Balanced", "Short transitions and bounded previews"),
             ("HIGH", "High · Rich", "Full transitions and more preview resources"),
             ("ULTRA", "Extreme · Full effects", "Highest supported display budget with limits")))
        self._draw_bool_row("ui_reduce_motion", "Reduce motion", "Show clear static states without decorative movement throughout Studio.")
        self._draw_enum_row(
            "generation_placeholder_effect", "Placeholder effect",
            "How a generation's placeholder in the scene shows it is still working. Random picks one per placeholder.",
            _PLACEHOLDER_EFFECT_CHOICES,
        )
        self._draw_enum_row(
            "generation_placeholder_progress", "Placeholder shows",
            "Time: how long it has run. Percent: an estimate, since most services report no progress.",
            (("TIME", "Time", ""), ("PERCENT", "Percent", "")),
        )
        self._draw_bool_row("generation_placeholder_splat_gather_always", "Splats always gather",
                            "On: a Gaussian splat's placeholder always shows gathering points of light, whatever the effect above.")
        self._draw_readonly_row("effects_recommendation", "Recommended", "Use the balanced profile when device capability is unknown.", _T("Medium · Balanced"))
        self._draw_bool_row("activity_island_reduce_motion", "Reduce activity island motion", "Additional motion reduction for the activity island.")
        self._draw_action_card_switch("reduced_motion", "Reduce card motion", "Additional motion reduction for action cards.")

    def _draw_settings_preferences(self) -> None:
        self._draw_settings_heading("Use preferences", "Customize your OS, then adjust each preference independently.")
        pref = get_pref()
        self._draw_start_page_startup_row(
            "studio_show_start_page_on_startup",
            "Show welcome page on startup",
            "Show the welcome page the first time Studio opens in each Blender session",
        )
        if first_run_state(pref) == "upgrade" and self._search_render is None:
            imgui.text_wrapped(_T("Your existing preferences are preserved. Customize whenever you are ready."))
        if pref.customization_draft:
            self._draw_action_row("resume_customization", "Continue customization", "Resume your saved choices without applying them yet.",
                                  "Continue customization", lambda: self._open_customization(resume=True))
        summary = " · ".join((_T(theme_manager.get_theme(pref.ui_theme).display_name),
                             _T("Muted" if pref.feedback_muted else "Sound configured"),
                             _T(pref.ui_effects_profile.title()),
                             _T("Automatic fit") if pref.ui_scale_mode == "AUTO" else f"{pref.ui_scale_percent}%"))
        self._draw_readonly_row("current_customization", "Current combination", "Themes, sound and interaction can be mixed freely.", summary)
        self._draw_action_row("open_customization", "Customize your InfHeartOS", "Reopen the quick or deep customization flow. Changes apply only after confirmation.",
                              "Customize my OS", self._open_customization)

    def _draw_settings_home(self) -> None:
        """Shortcuts edit the same RNA properties; search retains their original owners."""
        self._draw_settings_heading("Common Settings", "Frequently used display, sound and interaction settings")
        self._draw_mode_row("assistant_presence", "Mode",
                            "One choice for sound, commentary, heroes and cards.")
        # The Agent rows edit the same values as Models & Creation › Agent.
        self._draw_settings_heading("Agent", "How the Agent takes new messages and writes to you.")
        self._draw_compact_choice_row(
            "agent_append_behavior", "Default append behavior",
            "How new messages are delivered while an Agent turn is running.",
            (("followup", "Follow-up", "Deliver after the current turn."),
             ("steer", "Steer", "Inject at the next tool boundary.")),
            control_width=220.0,
        )
        self._draw_new_chat_settings_row()
        reply = self._get_agent_config().reply_settings()
        self._draw_compact_choice_row(
            "agent_reply:detail", "Reply detail",
            "Concise: only the result and what you need to do. Moderate: a sentence before key steps and a "
            "short summary. Detailed: the approach and reasons. Model default: no instruction.",
            _REPLY_DETAIL_CHOICES, control_width=320.0, current=reply["detail"],
            on_change=lambda value: self._set_agent_reply_settings(detail=value),
        )
        self._draw_agent_custom_instructions_row(
            "agent_reply:custom_instructions", "Custom instructions",
            "Applies to every Agent conversation, heroes and subtasks included; up to 1500 characters. "
            "They cannot grant permissions or skip approvals.",
            reply["custom_instructions"],
        )
        # Appearance: give the first group its own heading so the page no longer
        # opens with a headless block. Settings density stays with the full
        # appearance page; the common page keeps only the high-frequency items.
        self._draw_settings_heading("Appearance & Layout", "Theme, readable sizing and the shape of your workspace.")
        self._draw_theme_chips_row(
            "ui_theme", "Studio theme", "Palette used by the Studio panels and floating bars.",
            tuple(theme_manager.theme_items),
        )
        self._draw_compact_choice_row(
            "ui_scale_mode", "Interface size", "Choose automatic display adaptation or a custom interface size",
            (("AUTO", "Automatic fit", "Follow the current Blender window's display scale"),
             ("CUSTOM", "Custom", "Use your preferred interface size")),
            control_width=190.0,
        )
        if effective_scale_mode(get_pref()) == "CUSTOM":
            self._draw_int_row("ui_scale_percent", "Custom UI size (%)", "Adjust text, icons and controls together", 60, 400)
        self._draw_settings_heading("Sound and narration", "Control automatic feedback separately from media you play yourself.")
        self._draw_bool_row("feedback_muted", "Mute all feedback", "Immediately stop interface sounds, task alerts and character speech. Manual media playback keeps its own controls.")
        self._draw_bool_row("feedback_task_sounds_enabled", "Task alert sounds", "Sounds for task completion, failure and required attention.")
        self._draw_settings_heading("Interaction & Alerts", "Choose how helpers, suggestions and task updates appear.")
        self._draw_bool_row("ui_reduce_motion", "Reduce motion", "Show clear static states without decorative movement throughout Studio.")
        self._draw_start_page_startup_row(
            "studio_show_start_page_on_startup", "Show welcome page on startup",
            "Show the welcome page the first time Studio opens in each Blender session",
        )
        self._draw_card_hero_switches()

    def _draw_start_page_startup_row(self, row_id: str, label: str, description: str) -> bool:
        def control(_width: float, _height: float) -> None:
            changed, enabled = CustomWidgets.bool_toggle(
                "##value", get_pref().studio_show_start_page_on_startup, sound_key="switch")
            if changed:
                def save(_context: bpy.types.Context) -> None:
                    try:
                        set_start_page_on_startup(enabled)
                    except Exception:
                        logger.exception("Cannot save start-page preference")
                        self.app.push_error_message(_T("Could not save the start page preference. Please try again."))
                self.app.schedule_action(save)
        return self._draw_settings_row(row_id, label, description, control, control_width=54.0)

    def _suspend_for_customization(self) -> None:
        self._customization_return = (
            self._unified_category, self._unified_search,
            self._unified_advanced_sections.copy(), self._settings_focus_key,
            self._settings_highlight_key, self._unified_content_scroll,
            self._unified_navigation_scroll,
        )
        self._unified_open = False
        imgui.close_current_popup()

    def restore_after_customization(self) -> None:
        """Return to the same settings location without reopening defaults."""
        saved, self._customization_return = self._customization_return, None
        if saved is None:
            return
        (self._unified_category, self._unified_search,
         self._unified_advanced_sections, self._settings_focus_key,
         self._settings_highlight_key, content_scroll, navigation_scroll) = saved
        self._customization_restore_scroll = content_scroll, navigation_scroll
        self._unified_just_opened = False
        self._unified_open = True

    def _launch_customization(self, *, resume: bool = False, simulation: bool = False) -> None:
        if not self.app.open_customization(resume=resume, simulation=simulation, return_to_settings=True):
            self.restore_after_customization()

    def _open_customization(self, *, resume: bool = False) -> None:
        self._suspend_for_customization()
        self.app.schedule_action(lambda _context: self._launch_customization(resume=resume))

    def _simulate_first_install(self) -> None:
        if not get_pref().use_debug_mode:
            return
        self._suspend_for_customization()
        self.app.schedule_action(lambda _context: self._launch_customization(simulation=True))

    def _toggle_temporary_focus(self) -> None:
        set_focus_enabled(not focus_enabled())


    def _draw_settings_generation(self) -> None:
        if self._search_render is None:
            self._model_services_ui.draw()
        self._draw_settings_heading("Image, video and 3D services", "Generation retains its own parameters, prices and task history.")
        self._draw_bool_row("disable_system_prompt", "Disable system prompt", "Disable built-in generation guidance; some image editing helpers become unavailable.")
        self._draw_multiline_row("line_art_prompt", "Line-art prompt", "Prompt used by the line-art and reference extraction tool.")
        route_items = (
            ("auto", "Auto", "Let the Agent choose."),
            ("builtin_first", "Built-in first", "Prefer InfHeartOS services."),
            ("builtin_only", "Built-in only", "Do not match external generators."),
        )
        fallback_items = (
            ("ask", "Ask", "Ask before using an external generator."),
            ("auto", "Automatic", "Fallback after a built-in request fails."),
            ("never", "Never", "Never use an external fallback."),
        )
        self._draw_settings_columns(
            "generation_sources",
            lambda: self._draw_enum_row(
                "generation_image_route",
                "Image source",
                "Default source for image generation.",
                route_items,
                control_width=180.0,
            ),
            lambda: self._draw_enum_row(
                "generation_video_route",
                "Video source",
                "Default source for video generation.",
                route_items,
                control_width=180.0,
            ),
            lambda: self._draw_enum_row(
                "generation_model_route",
                "3D model source",
                "Default source for 3D model generation.",
                route_items,
                control_width=180.0,
            ),
        )
        self._draw_enum_row("generation_fallback", "External fallback", "What to do when the preferred source cannot fulfill a request.", fallback_items)
        self._draw_bool_row(
            "inherit_params_on_model_switch",
            "Keep prompt, references, and parameters when switching models",
            "When enabled, overwrite the switched-to model with the current prompt, references, and compatible parameters. When disabled, leave the target model's saved state unchanged.",
        )
        self._draw_settings_heading("Built-in model defaults", "These choices follow the service catalog and are not hard-coded to a single provider.")
        pref = get_pref()
        config = self._get_agent_config()
        default_model_renderers = []
        for generation_type, prop_name, label in [
            ("IMAGE_GENERATION", "generation_default_image_model", "Image"),
            ("VIDEO_GENERATION", "generation_default_video_model", "Video"),
            ("MODEL_GENERATION", "generation_default_3d_model", "3D model"),
        ]:
            items = pref.generation_default_model_items(generation_type)
            selected = config.generation_default_model(generation_type)
            available = {identifier: name for identifier, name, _description in items}
            value_label = _T("Follow service default") if not selected else available.get(selected, _T("Unavailable: {model}").format(model=selected))
            default_model_renderers.append(
                lambda prop_name=prop_name, label=label, value_label=value_label, items=items: self._draw_enum_row(
                    prop_name,
                    _T("{label} default model").format(label=_T(label)),
                    str(value_label),
                    items,
                    control_width=180.0,
                )
            )
        self._draw_settings_columns(
            "generation_default_models",
            *default_model_renderers,
        )
        self._draw_action_row(
            "refresh_generation_models",
            "Generation model catalog",
            "Reload the latest image, video, and 3D services available to Studio.",
            "Refresh generation models",
            lambda: bpy.ops.bas.refresh_generation_models("INVOKE_DEFAULT"),
        )
        self._draw_action_row("service_network", "Service connection", "Manage the shared connection in Network.", "Open Network", lambda: self.open_unified("network"))

    def _draw_settings_recognition(self) -> None:
        if self._search_render is None:
            self._recognition_settings_ui.draw()

    def _draw_settings_agent(self) -> None:
        if self._search_render is None:
            self._reasoning_defaults_ui.draw()
        self._draw_settings_heading("Agent", "Configure conversation behavior, tools and web access for Agent Mode.")
        self._draw_text_row("role_alias", "Role label", "Optional display name for the role center.")
        self._draw_enum_row(
            "agent_append_behavior",
            "Default append behavior",
            "How new messages are delivered while an Agent turn is running.",
            (("followup", "Follow-up", "Deliver after the current turn."), ("steer", "Steer", "Inject at the next tool boundary.")),
        )
        self._draw_new_chat_settings_row()
        self._draw_int_row("max_tool_rounds", "Maximum tool rounds", "Upper bound for one Agent turn.", 1, 256)
        self._draw_int_row(
            "agent_max_retries",
            "Maximum request retries",
            "Automatic retries for transient model request failures; 0 disables.",
            0,
            10,
        )
        self._draw_int_row(
            "agent_task_token_limit",
            "Task token limit (thousands)",
            "Pause a task once it has used this many thousand model tokens since your last message; 0 means "
            "no limit. A token limit is not a spending limit: what a token costs depends on the model.",
            0,
            100000,
        )
        config = self._get_agent_config()
        def open_agent_configuration() -> None:
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
            self.app.agent_panel.request_configuration_popup()
            self._unified_open = False
            imgui.close_current_popup()

        self._draw_action_row(
            "open_agent_configuration",
            "Agent configuration",
            "Configure tools, permissions and conversation behavior.",
            "Open Agent configuration",
            open_agent_configuration,
        )
        self._draw_action_row(
            "open_agent_configuration_folder",
            "Agent configuration folder",
            str(config.data_dir),
            "Open folder",
            lambda: open_dir(str(config.data_dir)),
        )

        self._draw_settings_heading("Replies", "How the Agent writes to you, in every conversation.")
        reply = config.reply_settings()
        self._draw_compact_choice_row(
            "agent_reply:detail",
            "Reply detail",
            "Concise: only the result and what you need to do. Moderate: a sentence before key steps and a "
            "short summary. Detailed: the approach and reasons. Model default: no instruction.",
            _REPLY_DETAIL_CHOICES,
            control_width=320.0,
            current=reply["detail"],
            on_change=lambda value: self._set_agent_reply_settings(detail=value),
            description_essential=True,
        )
        self._draw_agent_custom_instructions_row(
            "agent_reply:custom_instructions",
            "Custom instructions",
            "Applies to every Agent conversation, heroes and subtasks included; up to 1500 characters. For "
            "example: name objects in English, use centimeters. They cannot grant permissions or skip approvals.",
            reply["custom_instructions"],
        )

        self._draw_settings_heading("Creating objects", "How the Agent makes objects in the scene.")
        self._draw_compact_choice_row(
            "agent_creation:mode",
            "Creation method",
            "Auto: objects with a specific shape (furniture, characters, props) are made with AI generation; "
            "layout, floors and simple shapes are built directly. Generate first: AI generation for every "
            "object it can make. Model by hand: generation only when you ask. Generation spends Genesis CP and "
            "asks for approval.",
            _CREATION_MODE_CHOICES,
            control_width=320.0,
            current=config.creation_settings()["mode"],
            on_change=lambda value: self._set_agent_creation_settings(mode=value),
            description_essential=True,
        )

        self._draw_settings_heading(
            "Web access",
            "web_search uses the official search service and bills each search to "
            "your Genesis CP. These settings are shared with Agent Mode configuration.",
        )
        web = config.web_settings()
        self._draw_agent_web_bool_row(
            "enabled",
            "Web tools",
            "Expose web_search and web_fetch to the Agent.",
            bool(web["enabled"]),
        )

        self._draw_settings_heading(
            "Runtime limits",
            "Bound each web request, extracted page, and cache lifetime.",
        )
        self._draw_settings_columns(
            "agent_web_result_limits",
            lambda: self._draw_agent_web_int_row(
                "max_results",
                "Maximum search results",
                "Default result count returned by web_search.",
                int(web["max_results"]),
            ),
            lambda: self._draw_agent_web_int_row(
                "max_fetch_chars",
                "Maximum fetch characters",
                "Maximum extracted text returned for one page.",
                int(web["max_fetch_chars"]),
            ),
        )
        self._draw_settings_columns(
            "agent_web_timeouts",
            lambda: self._draw_agent_web_int_row(
                "search_timeout",
                "Search timeout (seconds)",
                "Maximum time allowed for one web search.",
                int(web["search_timeout"]),
            ),
            lambda: self._draw_agent_web_int_row(
                "fetch_timeout",
                "Fetch timeout (seconds)",
                "Maximum time allowed for one fetched page.",
                int(web["fetch_timeout"]),
            ),
        )
        self._draw_agent_web_int_row(
            "cache_ttl_seconds",
            "Cache TTL (seconds)",
            "Set to 0 to disable the web result cache.",
            int(web["cache_ttl_seconds"]),
        )

    def _draw_settings_tools(self) -> None:
        self._draw_settings_heading("Tools & Extensions", "Connect Studio capabilities to compatible local tools and extensions.")

        def open_runtime_environment() -> None:
            self._unified_open = False
            imgui.close_current_popup()
            self.app.component_center.open()

        # The top row keeps no permanent runtime control; this is its full entry.
        self._draw_action_row(
            "runtime_environment",
            "Runtime environment",
            "Check and prepare scene tools, extensions and model services.",
            "Open",
            open_runtime_environment,
        )
        self._draw_settings_heading("Built-in MCP", "Expose InfHeartOS generation tools to compatible local clients.")
        self._draw_bool_row("enable_builtin_mcp_server", "Enable built-in MCP server", "Start the authenticated localhost Streamable HTTP server.")
        self._draw_int_row("builtin_mcp_port", "MCP port", "Preferred localhost port; nearby ports are tried if it is busy.", 1024, 65535)
        try:
            from ..agent import get_builtin_mcp_server

            snapshot = get_builtin_mcp_server().snapshot()
            status = str(snapshot.get("status", "unknown")).title()
            endpoint = str(snapshot.get("endpoint") or _T("No active endpoint"))
            self._draw_action_row(
                "restart_builtin_mcp_server",
                _T("Status: {status}").format(status=status),
                endpoint,
                "Restart MCP server",
                lambda: bpy.ops.bas.restart_builtin_mcp_server("INVOKE_DEFAULT"),
            )
            self._draw_action_row(
                "copy_builtin_mcp_config",
                "MCP client configuration",
                "Copy the current authenticated endpoint configuration.",
                "Copy MCP config",
                lambda: bpy.ops.bas.copy_builtin_mcp_config("INVOKE_DEFAULT"),
            )
        except Exception as exc:
            self._draw_readonly_row(
                "builtin_mcp_error",
                "Built-in MCP status",
                "The local server state could not be read.",
                str(exc),
            )

        self._draw_settings_heading("Placement tool", "Fine-tune the placement gizmo and snapping behavior.")
        self._draw_bool_row(
            "bas_transform_snap_surface", "Snap to surface",
            "On: a drag places objects on surfaces and Ctrl moves them. Off: a drag moves and Ctrl places.",
        )
        self._draw_enum_row(
            "bas_corner_drag", "Corner drag",
            "Keep ratio: a corner scales evenly and Shift frees it. Free stretch: the reverse. Alt scales about the centre.",
            (("EVEN", "Keep ratio", ""), ("FREE", "Free stretch", "")),
        )
        self._draw_enum_row(
            "bas_place_align_mode", "Surface alignment",
            "Placed and dropped objects follow model surfaces in Auto; C flips it for one drag.",
            (("AUTO", "Auto", ""), ("ALWAYS", "Always", ""), ("OFF", "Off", "")),
        )
        self._draw_bool_row("bas_place_tool_use_event_handle_all", "Handle all placement events", "Let the placement gizmo consume all relevant pointer events.")
        self._draw_float_row("bas_place_tool_gizmo_alpha", "Gizmo opacity", "Opacity of the placement gizmo.", 0.1, 1.0)
        angle_renderers = tuple(
            lambda prop_name=prop_name, label=label, minimum=minimum, maximum=maximum: self._draw_int_row(
                prop_name,
                label,
                "Placement snapping angle in degrees.",
                minimum,
                maximum,
                control_width=180.0,
            )
            for prop_name, label, minimum, maximum in (
                ("bas_pt_event_normal_adsorption_angle", "Snap angle", 1, 180),
                ("bas_pt_event_ctrl_adsorption_angle", "Shift snap angle", 1, 180),
                ("bas_pt_event_alt_adsorption_angle", "Alt snap angle", 1, 180),
            )
        )
        self._draw_settings_columns("placement_snap_angles", *angle_renderers)
        z_step_renderers = tuple(
            lambda prop_name=prop_name, label=label: self._draw_float_row(
                prop_name,
                label,
                "Placement snapping Z offset.",
                0.01,
                180.0,
                control_width=180.0,
            )
            for prop_name, label in (
                ("bas_pt_event_normal_adsorption_z_offset", "Snap Z step"),
                ("bas_pt_event_ctrl_adsorption_z_offset", "Shift snap Z step"),
                ("bas_pt_event_alt_adsorption_z_offset", "Alt snap Z step"),
            )
        )
        self._draw_settings_columns("placement_snap_z_steps", *z_step_renderers)

        pref = get_pref()
        place = getattr(pref, "bas_place_tool_prefs", None)
        bbox = getattr(place, "bbox", None)
        gizmo = getattr(place, "gz", None)
        if bbox is not None:
            self._draw_settings_columns(
                "placement_bbox_geometry",
                lambda: self._draw_float_pointer_row(
                    bbox,
                    "offset",
                    "Bounding-box offset",
                    0.0,
                    0.001,
                    control_width=180.0,
                ),
                lambda: self._draw_float_pointer_row(
                    bbox,
                    "width",
                    "Bounding-box width",
                    1.0,
                    5.0,
                    control_width=180.0,
                ),
            )
            self._draw_bool_pointer_row(bbox, "coll_alert", "Collision alert", "Highlight collisions while placing.")
            self._draw_settings_columns(
                "placement_bbox_colors",
                lambda: self._draw_color_pointer_row(
                    bbox,
                    "color",
                    "Bounding-box color",
                    control_width=180.0,
                ),
                lambda: self._draw_color_pointer_row(
                    bbox,
                    "color_alert",
                    "Collision color",
                    control_width=180.0,
                ),
            )
        if gizmo is not None:
            self._draw_float_pointer_row(gizmo, "scale_basis", "Gizmo scale", 0.1, 2.0)
            self._draw_color_pointer_row(gizmo, "color", "Gizmo color")

        self._draw_settings_heading("Scatter brush", "Brush colors and width.")
        scatter = getattr(pref, "bas_scatter_tool_prefs", None)
        if scatter is not None:
            self._draw_float_pointer_row(scatter, "ring_width", "Brush width", 1.0, 10.0)
            self._draw_settings_columns(
                "scatter_colors",
                lambda: self._draw_color_pointer_row(
                    scatter,
                    "ring_color",
                    "Brush color",
                    control_width=180.0,
                ),
                lambda: self._draw_color_pointer_row(
                    scatter,
                    "ring_color_erase",
                    "Erase color",
                    control_width=180.0,
                ),
            )

    def _draw_float_pointer_row(
        self,
        owner,
        prop_name: str,
        label: str,
        minimum: float,
        maximum: float,
        *,
        control_width: float = 236.0,
    ) -> bool:
        owner_key = self._settings_pointer_key(owner, prop_name)
        default_value = self._settings_property_default(owner, prop_name)

        def control(width: float, height: float) -> None:
            drag = self._unified_drags.get(owner_key)
            if drag is None:
                drag = Drag(drag_style(), f"##UnifiedPointerDrag_{owner_key}")
                self._unified_drags[owner_key] = drag
            span = max(0.0, float(maximum) - float(minimum))
            precision = 4 if span <= 0.01 else (3 if span <= 0.1 else 2)
            speed = max(span / 100.0, 10 ** (-precision))
            drag_width, gap, reset_size = self._settings_numeric_widths(
                width,
                height,
                default_value is not None,
            )
            changed, value = (
                drag.style(drag_style())
                .size(drag_width, height)
                .range(minimum, maximum)
                .speed(speed)
                .fmt(f"%.{precision}f")
                .reset_to(default_value)
                .render(float(getattr(owner, prop_name)))
            )
            if changed:
                setattr(owner, prop_name, float(value))
            if default_value is not None:
                imgui.same_line(0.0, gap)
                if self._draw_settings_reset_button(owner_key, reset_size):
                    setattr(owner, prop_name, float(default_value))

        return self._draw_settings_row(
            owner_key,
            label,
            "",
            control,
            control_width=control_width,
        )

    def _draw_bool_pointer_row(self, owner, prop_name: str, label: str, description: str) -> bool:
        owner_key = self._settings_pointer_key(owner, prop_name)

        def control(_width: float, _height: float) -> None:
            changed, value = CustomWidgets.bool_toggle(
                "##pointer",
                bool(getattr(owner, prop_name)),
                sound_key="switch",
            )
            if changed:
                setattr(owner, prop_name, bool(value))

        return self._draw_settings_row(
            owner_key,
            label,
            description,
            control,
            control_width=54.0,
        )

    def _draw_color_pointer_row(
        self,
        owner,
        prop_name: str,
        label: str,
        *,
        control_width: float = 236.0,
    ) -> bool:
        owner_key = self._settings_pointer_key(owner, prop_name)
        default_value = self._settings_property_default(owner, prop_name)
        swatch_height = max(imgui.get_text_line_height() * 1.6, 26.0)

        def control(_width: float, _height: float) -> None:
            color = getattr(owner, prop_name)
            changed, value = CustomWidgets.color_edit_swatch(
                f"UnifiedSettingsColor_{owner_key}",
                color,
                width=_width,
                show_alpha=len(color) >= 4,
                popup_id=f"UnifiedSettingsColorPicker_{owner_key}",
                context=getattr(self.app, "context", None),
            )
            reset = try_backspace_reset(default_value)
            if reset is not None:
                changed, value = True, reset
            if changed:
                color[:] = value

        return self._draw_settings_row(
            owner_key,
            label,
            "",
            control,
            control_width=control_width,
            control_height=swatch_height,
        )

    def _draw_settings_safety(self) -> None:
        self._draw_settings_heading("Safety & Permissions", "Set the default permission policy for an Agent before it modifies files or uploads reference assets.")
        profile_items = (("guarded", "Guarded", "Ask before coding changes, shell commands, and uploads."), ("balanced", "Balanced", "Auto-approve bounded generation requests."), ("trusted_project", "Trusted project", "Allow persistent file rules inside a bound workspace."))
        self._draw_enum_row("security_profile", "Security profile", "Default Agent permission policy.", profile_items)
        self._draw_settings_columns(
            "safety_generation_permissions",
            lambda: self._draw_bool_row(
                "auto_approve_generation",
                "Auto-approve generation",
                "Allow requests when all configured budgets pass.",
            ),
            lambda: self._draw_bool_row(
                "allow_reference_uploads",
                "Allow reference uploads",
                "Allow budgeted generation rules to upload local reference images.",
            ),
        )
        self._draw_settings_columns(
            "safety_credit_caps",
            lambda: self._draw_int_row(
                "max_credits_per_request",
                "Per-request credit cap",
                "Use 0 for unlimited.",
                0,
                1_000_000,
                control_width=180.0,
            ),
            lambda: self._draw_int_row(
                "max_credits_per_session",
                "Per-chat credit cap",
                "Use 0 for unlimited.",
                0,
                1_000_000,
                control_width=180.0,
            ),
            lambda: self._draw_int_row(
                "max_credits_per_day",
                "Daily credit cap",
                "Use 0 for unlimited.",
                0,
                1_000_000,
                control_width=180.0,
            ),
        )
        self._draw_action_row(
            "restore_safe_defaults",
            "Safe defaults",
            "Restore the protected permission policy and the recommended generation budgets.",
            "Restore safe defaults",
            lambda: bpy.ops.bas.reset_agent_security_defaults("INVOKE_DEFAULT"),
        )
        self._draw_action_row(
            "clear_permission_audit",
            "Permission audit",
            "Clear locally stored permission decisions and audit entries.",
            "Clear permission audit",
            lambda: bpy.ops.bas.clear_agent_permission_audit("INVOKE_DEFAULT"),
        )

    def _draw_settings_media(self) -> None:
        self._draw_settings_heading("Data & Storage", "Choose where generated files live and how account data is retained.")
        self._draw_output_directory_row()
        self._draw_asset_library_path_row()
        self._draw_bool_row("collect_version_data", "Share version and hardware data", "Help improve compatibility by sending version and hardware information.")
        self._draw_bool_row("save_generated_images_to_cloud", "Save generated images to cloud", "Keep a cloud copy of stable-mode images to prevent loss.")
        self._draw_settings_heading("Reference assets", "Control how image, video, and model references are displayed.")
        self._draw_bool_row("use_bpy_image_load", "Use Blender image loading", "Use Blender's image loader for reference textures.")
        self._draw_enum_row("reference_thumbnail_display_mode", "Thumbnail fit", "How reference thumbnails fit their cells.", (("FIT", "Fit", "Show the complete image."), ("FILL", "Fill", "Crop overflow to fill the cell."), ("STRETCH", "Stretch", "Stretch to fill the cell.")))
        self._draw_settings_columns(
            "media_reference_size_names",
            lambda: self._draw_int_row(
                "reference_asset_cell_size",
                "Reference asset size",
                "Thumbnail size in pixels.",
                60,
                200,
                control_width=180.0,
            ),
            lambda: self._draw_bool_row(
                "show_reference_asset_names",
                "Show asset names",
                "Show names under reference thumbnails.",
            ),
        )
        self._draw_settings_heading("Video hover preview", "Preview video references without opening a separate window.")
        self._draw_settings_columns(
            "media_video_preview",
            lambda: self._draw_float_row(
                "video_hover_preview_scale",
                "Preview scale",
                "Scale factor for hover playback.",
                0.1,
                10.0,
                control_width=180.0,
            ),
            lambda: self._draw_int_row(
                "video_hover_preview_fixed_width",
                "Preview width",
                "Base hover playback width in pixels.",
                64,
                8192,
                control_width=180.0,
            ),
        )

    def _draw_inbox_settings(self) -> None:
        def control(_width: float, _height: float) -> None:
            inbox = self.app.inbox_window
            changed, value = CustomWidgets.bool_toggle(
                "##InboxNewMail", inbox.notifications_enabled, sound_key="switch",
            )
            if changed:
                inbox.set_notifications_enabled(value)

        self._draw_settings_row(
            "inbox_notifications", "New mail pop-up",
            "Briefly show reminders for new mail and feedback replies. Unread counts remain visible when this is off.",
            control, control_width=54.0,
        )

    def _draw_settings_audio(self) -> None:
        self._draw_settings_heading("Sound and narration", "Control automatic feedback separately from media you play yourself.")
        self._draw_bool_row("feedback_muted", "Mute all feedback", "Immediately stop interface sounds, task alerts and character speech. Manual media playback keeps its own controls.")
        self._draw_bool_row("sound_enabled", "Interface sounds", "Sounds for buttons and other interface operations.")
        self._draw_bool_row("feedback_task_sounds_enabled", "Task alert sounds", "Sounds for task completion, failure and required attention.")
        self._draw_float_row("sound_volume", "Sound effects volume", "Volume for interface sounds and task alerts.", 0.0, 5.0, control_width=180.0)
        self._draw_action_row("choose_voice_theme", "Interface sound pack", "Preview and select the collection used for interface feedback.",
            "Choose sound pack", self._request_audio_selection)
        self._draw_character_voice_settings()

    def _request_audio_selection(self) -> None:
        self._audio_selection_requested = True

    def _preview_character_voice(self, voice: str) -> None:
        def preview(_context):
            island = getattr(self.app, "activity_island", None)
            if island is None:
                return
            if island._commentary is None:
                from ..component.live_commentary import LiveCommentary
                island._commentary = LiveCommentary(self.app, island)
            if voice:
                island._commentary.preview_voice(voice,
                    scene=getattr(get_pref(), "activity_narration_preview_scene", "NORMAL"),
                    role_key=getattr(self, "_character_role_id", "__default__"))
            else:
                island._commentary.stop_voice_preview()
        self.app.schedule_action(preview)

    def _draw_character_voice_settings(self) -> None:
        from ..component.character_voice_settings import draw_character_voice_settings
        draw_character_voice_settings(self)

    def _draw_settings_network(self) -> None:
        self._draw_settings_heading("Network & Privacy", "Keep connectivity and telemetry choices in one place.")
        self._draw_bool_row("proxy_enabled", "Enable proxy", "Use a proxy for InfHeartOS network requests.")
        self._draw_text_row("proxy_url", "Proxy URL", "For example http://127.0.0.1:7890.", control_width=280.0)
        self._draw_action_row(
            "proxy_test",
            "Test proxy",
            "Send one request through the proxy URL to check that it works.",
            "Testing..." if self._proxy_check_running else "Test proxy",
            self._start_proxy_check,
        )
        self._draw_settings_heading("Message webhook", "Forward completed Agent notifications to a messaging service.")
        self._draw_bool_row("webhook_enabled", "Enable message webhook", "Send notifications through the configured provider.")
        self._draw_enum_row(
            "webhook_provider",
            "Webhook provider",
            "Messaging service that receives notifications.",
            WEBHOOK_PROVIDER_ITEMS,
        )
        self._draw_text_row("webhook_url", "Webhook URL", "Keep this endpoint private.", password=True, control_width=280.0)
        self._draw_text_row(
            "webhook_secret",
            "Signing secret / token",
            "Optional signing secret, or bearer token for Generic JSON.",
            password=True,
            control_width=280.0,
        )

    def _start_proxy_check(self) -> None:
        if self._proxy_check_running:
            return
        self._proxy_check_running = True
        proxy_url = str(get_pref().proxy_url)
        Thread(target=self._run_proxy_check, args=(proxy_url,), daemon=True).start()

    def _run_proxy_check(self, proxy_url: str) -> None:
        result = check_proxy(proxy_url)

        def report(_context: bpy.types.Context) -> None:
            self._proxy_check_running = False
            if result.ok:
                self.app.push_success_message(
                    _T("Proxy is working ({latency} ms)").format(latency=result.latency_ms))
            else:
                logger.warning("Proxy check failed: %s", result.error)
                self.app.push_error_message(_T("Proxy is not reachable") + ": " + result.error)

        self.app.schedule_action(report)

    def _draw_settings_updates(self) -> None:
        self._draw_settings_heading(
            "About & Updates", "Check the current version, then check for and install new InfHeartOS releases.")
        if self._search_row_matches("update_version", "About & Updates", "Check for updates"):
            self._draw_update_version_card()
        self._draw_settings_heading("Update preferences")
        self._draw_bool_row("auto_check_updates", "Check for updates on startup",
                            "Request version information in the background; nothing is downloaded automatically.")
        self._draw_bool_row("update_reveal_enabled", "Show the new release presentation",
                            "Present a newly published version when Studio opens; otherwise only a dot appears.")
        skipped = get_pref().skipped_update_version
        if skipped:
            self._draw_action_row("clear_skipped_update", "Skipped version",
                                  _T("{version} — the reveal for this version will not pop up again.").format(
                                      version=skipped),
                                  "Restore reminders", self._clear_skipped_update)
        # Search results keep to the settings; the notes stay on the page.
        if self._search_render is None:
            self._draw_settings_heading("Release notes (from the release channel)")
            self._draw_update_release_notes()

    def _draw_update_version_card(self) -> None:
        unit = self._unified_unit or (lambda value: float(value))
        u = ui_unit(self.app.screen_scale)
        fonts = UpdateFonts.from_manager(self.app.font_manager)
        colors = update_presentation_colors()
        job = UpdateService.job
        latest = self.app.update_window.latest_version()
        available = UpdateService.is_update_available()
        refreshing = UpdateService.is_refreshing
        if refreshing:
            status, ok = _T("Checking…"), False
        elif UpdateService.version_info is None:
            status, ok = _T("Not checked"), False
        elif available and UpdateService.is_force_update():
            status, ok = _T("Required update: {version}").format(version=latest), False
        elif available:
            status, ok = _T("Update available: {version}").format(version=latest), False
        else:
            status, ok = _T("Up to date"), True
        facts: list[tuple[str, str]] = []
        if latest:
            facts.append((_T("Latest version"), latest))
        facts.append((_T("Last checked"), format_checked_at(UpdateService.checked_at, time.time())))
        spec = VersionCardSpec("InfHeartOS " + get_addon_version_str(), status, ok, tuple(facts))
        update_label = ""
        if job.active or job.phase != "idle":
            update_label = _T("View update")
        elif available:
            update_label = _T("Update to {version}").format(version=latest)
        check_label = _T("Checking…") if refreshing else _T("Check for updates")
        # scene_button draws its label with the current font at label_size * unit.
        imgui.push_font(imgui.get_font(), 15 * u)
        try:
            check_w = imgui.calc_text_size(check_label)[0] + 72 * u
            update_w = imgui.calc_text_size(update_label)[0] + 72 * u if update_label else 0.0
        finally:
            imgui.pop_font()
        gap, button_h = 10 * u, 40 * u
        buttons_w = check_w + (gap + update_w if update_label else 0.0)
        origin = tuple(imgui.get_cursor_screen_pos())
        width = max(1.0, imgui.get_content_region_avail()[0])
        stacked = width - buttons_w - 44 * u < 360 * u
        card_h = version_card_height(u)
        rounding = min(card_h * .5, max(unit(18), get_theme().radius.card))
        draw_version_card(imgui.get_window_draw_list(), origin, width, 0.0 if stacked else buttons_w + 22 * u,
                          spec, fonts, colors, u, rounding)
        if stacked:
            x, y = origin[0], origin[1] + card_h + 12 * u
        else:
            x, y = origin[0] + width - 22 * u - buttons_w, origin[1] + (card_h - button_h) * .5
        imgui.set_cursor_screen_pos((x, y))
        if scene_button("##SettingsCheckUpdates", check_label, icon="" if refreshing else material_icon("update"),
                        size=(check_w, button_h), unit=u, enabled=not refreshing, label_size=15):
            UpdateService.update_addon_version_info()
        if refreshing:
            lo = imgui.get_item_rect_min()
            draw_refresh_icon_visual("settings_update_check", _SETTINGS_RESET_ICON, lo[0] + 29 * u,
                                     lo[1] + button_h * .5, 22 * u, hovered=True, tint_col=_SETTINGS_TEXT)
        if update_label:
            imgui.set_cursor_screen_pos((x + check_w + gap, y))
            if scene_button("##SettingsInstallUpdate", update_label, icon=material_icon("download"),
                            size=(update_w, button_h), unit=u, primary=True, label_size=15, sound_key="confirm"):
                self._start_update_from_settings(latest)
        bottom = y + button_h if stacked else origin[1] + card_h
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((width, bottom - origin[1]))
        imgui.dummy((0.0, unit(12)))

    def _start_update_from_settings(self, version: str) -> None:
        job = UpdateService.job
        if not job.active and job.phase == "idle":
            job.reset()
            try:
                UpdateService.start_update(version)
            except ValueError as error:
                logger.warning(str(error))
                UpdateService.update_addon_version_info()
        self._request_update_handoff()

    def _update_changelog_views(self) -> tuple[ChangelogView, ...]:
        blocks = UpdateService.changelog()
        latest, current = _T("Latest"), _T("Current version")
        installed = tuple(get_addon_version())
        key = (blocks, latest, current, installed)
        if key != self._update_views_key:
            newest = next((block.version for block in blocks if block.version is not None), None)
            self._update_views = tuple(ChangelogView(
                block.label, block.date,
                tuple(text for text, on in ((latest, block.version is not None and block.version == newest),
                                            (current, block.version == installed)) if on),
                block.entries) for block in blocks)
            self._update_views_key = key
        return self._update_views

    def _draw_update_release_notes(self) -> None:
        views = self._update_changelog_views()
        if not views:
            self._draw_readonly_row("release_notes_empty", "Release notes (from the release channel)",
                                    "", _T("This release has no changelog."))
            return
        u = ui_unit(self.app.screen_scale)
        fonts = UpdateFonts.from_manager(self.app.font_manager)
        pad_x, pad_y = self._settings_item_padding()
        width = max(1.0, imgui.get_content_region_avail()[0] - pad_x * 2)
        layout = layout_changelog(views, width, fonts, u)
        # The first header carries a 12u lead-in that the card padding already provides.
        body_h = max(1.0, layout.height - 12 * u)
        if self._begin_settings_item("release_notes", body_h + pad_y * 2):
            origin = imgui.get_cursor_screen_pos()
            draw_changelog(imgui.get_window_draw_list(), (origin[0], origin[1] - 12 * u), layout,
                           update_presentation_colors())
            imgui.dummy((width, body_h))
        self._end_settings_item()

    def _request_update_handoff(self) -> None:
        self._update_handoff_requested = True

    def _clear_skipped_update(self) -> None:
        get_pref().skipped_update_version = ""

    def _open_translation_proofreading(self) -> None:
        self._unified_open = False
        imgui.close_current_popup()
        self.app.translation_workbench.open()

    def _draw_settings_advanced(self) -> None:
        self._draw_settings_heading("Developer Options", "Developer switches are intentionally grouped away from daily controls.")
        if INDEX_PACKAGED:
            self._draw_action_row(
                "translation_proofreading", "Translation proofreading", "Review translations and locate interface text",
                "Open proofreading", self._open_translation_proofreading,
            )
        self._draw_bool_row(
            "show_theme_editor",
            "Theme editor",
            "Edit the active theme live in the viewport.",
        )
        self._draw_bool_row(
            "show_component_style_gallery",
            "Component style gallery",
            "Show the in-viewport theme and component gallery.",
        )
        for prop_name, label, description in (
            ("enable_experimental_features", "Experimental features", "Enable features that may be unstable."),
            ("use_debug_mode", "Development mode", "Enable development diagnostics."),
            ("bas_place_tool_debug_overlay", "Placement coordinates", "Show the placement pivot coordinates while placing objects."),
            ("use_dev_ui", "Development UI", "Use development-only UI surfaces."),
            ("debug_native_image_edit", "Debug Native Image Editor", "Show image, mask and task diagnostics in Blender's native Image Editor"),
            ("use_dev_environment", "Development environment", "Use development service URLs."),
            ("force_show_generation_interface", "Force generation interface", "Show generation controls even before model sync completes."),
            ("enable_profiler_overlay", "Profiler overlay", "Show real-time performance data in the viewport."),
            ("enable_gpu_batch_cache", "GPU Batch Cache", "Reuse unchanged UI geometry on the GPU"),
            ("debug_show_vfx_gallery", "VFX gallery", "Show the VFX gallery panel."),
            ("generate_virtual_asset_test_artifacts", "Virtual asset test artifacts", "Generate source-checkout test prompts and references."),
        ):
            self._draw_bool_row(prop_name, label, description)
        imgui.begin_disabled(not get_pref().use_debug_mode)
        try:
            self._draw_action_row(
                "simulate_first_install", "Simulate first installation",
                "Enable Development mode to rehearse initial customization from defaults without changing settings or saved drafts.",
                "Simulate first installation", self._simulate_first_install,
            )
        finally:
            imgui.end_disabled()
        if self._draw_collapsible_settings_section(
            "development_endpoints",
            "Development endpoints",
            "Only used when the development environment switch is enabled.",
        ):
            self._draw_text_row("dev_api_base_url", "Development API URL", "Override the API base URL.", control_width=280.0)
            pref = get_pref()
            imgui.begin_disabled(not pref.use_dev_environment)
            try:
                self._draw_bool_row("use_tripo_staging", "Tripo staging",
                                    "Use the selected region's Tripo staging servers and a separate sign-in.")
            finally:
                imgui.end_disabled()
            imgui.begin_disabled(pref.use_dev_environment and pref.use_tripo_staging)
            try:
                self._draw_text_row("dev_tripo_api_base_url", "Dev Tripo API Base URL", "Override the Tripo base URL chosen by region and environment.", control_width=280.0)
                self._draw_text_row("dev_tripo_token", "Dev Tripo API Key", "Hand-entered Tripo key that replaces the device-authorized one.", password=True, control_width=280.0)
            finally:
                imgui.end_disabled()
